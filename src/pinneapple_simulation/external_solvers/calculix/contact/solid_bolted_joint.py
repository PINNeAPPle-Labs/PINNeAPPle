"""Civil stationary bolted plate joint with native solid pretension and contact.

Three-dimensional linear-elastic prismatic wedge elements form actual holed
plates and an idealized continuous headed fastener. No thread stress, bolt
failure, torque calculation, qualification, or bearing after clearance.
"""

from dataclasses import dataclass

import numpy as np

LIMITATIONS = (
    "Stationary civilian bolted joint; full 3D solid wedge fastener with idealized "
    "integral circular head and nut, explicit pretension section, actual annular "
    "holes, frictionless head/nut seats and Coulomb plate interface. Small-strain "
    "elasticity, imposed lateral displacement, force-controlled pretension retained "
    "during lateral loading; no actual tightening torque, thread roots, fatigue, "
    "plasticity, shank-hole bearing, joint rating or code qualification."
)
DATUM_K = 1000.0


@dataclass(frozen=True)
class SolidBoltConfig:
    plate_outer_radius_m: float = 0.016
    hole_radius_m: float = 0.0044
    shank_radius_m: float = 0.004
    head_radius_m: float = 0.0075
    plate_thickness_m: float = 0.004
    head_thickness_m: float = 0.003
    young_modulus_pa: float = 200e9
    poisson_ratio: float = 0.3
    preload_n: float = 1000.0
    friction: float = 0.2
    lateral_m: float = 8e-6
    theta_cells: int = 16
    plate_radial_cells: int = 3
    shank_radial_cells: int = 2
    axial_cells: int = 2
    time_step: float = 0.25


def validate(c):
    if not (
        0 < c.shank_radius_m < c.hole_radius_m < c.head_radius_m < c.plate_outer_radius_m
        and 0 < c.head_thickness_m < c.plate_outer_radius_m
        and 0 < c.plate_thickness_m < c.plate_outer_radius_m
        and c.theta_cells >= 12
        and c.theta_cells % 4 == 0
        and c.plate_radial_cells >= 2
        and c.shank_radial_cells >= 1
        and c.axial_cells >= 2
        and 0 < c.young_modulus_pa
        and 0 < c.poisson_ratio < 0.5
        and 0 < c.preload_n
        and 0 < c.friction <= 0.4
        and 0 <= c.lateral_m < 0.25 * (c.hole_radius_m - c.shank_radius_m)
        and 0.01 <= c.time_step <= 0.5
    ):
        raise ValueError("Invalid geometry, preload, contact, or discretization")
    if c.preload_n / (np.pi * c.shank_radius_m**2) > 0.0005 * c.young_modulus_pa:
        raise ValueError("Reference restricted to modest elastic nominal preload")


def cross_mesh(radii, n):
    """Counterclockwise triangles on concentric rings; optional central fan."""
    theta = np.arange(n) * 2 * np.pi / n
    points = []
    rings = []
    for r in radii:
        if r == 0:
            rings.append(np.array([len(points)]))
            points.append([0.0, 0.0])
        else:
            rings.append(np.arange(len(points), len(points) + n))
            points.extend(np.column_stack((r * np.cos(theta), r * np.sin(theta))))
    triangles = []
    bands = []
    for k, (inner, outer) in enumerate(zip(rings[:-1], rings[1:], strict=True)):
        for j in range(n):
            j1 = (j + 1) % n
            if len(inner) == 1:
                triangles.append([inner[0], outer[j], outer[j1]])
                bands.append(k)
            else:
                triangles.extend(
                    ([inner[j], outer[j], outer[j1]], [inner[j], outer[j1], inner[j1]])
                )
                bands.extend((k, k))
    return np.array(points), np.array(triangles), np.array(bands), rings


def geometry(c):
    validate(c)
    h = c.plate_thickness_m
    hb = c.head_thickness_m
    plate_r = np.r_[
        np.linspace(c.hole_radius_m, c.head_radius_m, c.plate_radial_cells + 1),
        np.linspace(c.head_radius_m, c.plate_outer_radius_m, c.plate_radial_cells + 1)[1:],
    ]
    bolt_r = np.r_[
        np.linspace(0, c.shank_radius_m, c.shank_radial_cells + 1),
        np.linspace(c.shank_radius_m, c.head_radius_m, c.plate_radial_cells + 1)[1:],
    ]
    xyz = []
    cells = []
    mat = []
    surfaces = {}
    sets = {}
    physical_face = {}

    def part(radii, levels, part_id, active_bands):
        p, tri, bands, rings = cross_mesh(radii, c.theta_cells)
        ids = {}
        es = []
        for iz in range(len(levels) - 1):
            chosen = np.flatnonzero(bands < active_bands[iz])
            local = []
            for it in chosen:
                conn = []
                for k in (iz, iz + 1):
                    for j in tri[it]:
                        key = k, int(j)
                        if key not in ids:
                            ids[key] = len(xyz) + 1
                            xyz.append([*p[j], levels[k]])
                        conn.append(ids[key])
                cells.append(conn)
                mat.append(part_id)
                local.append((len(cells), int(it)))
            es.append(local)
        return p, tri, bands, rings, ids, es

    parts = []
    for i, z in enumerate((0.0, h)):
        levels = np.linspace(z, z + h, c.axial_cells + 1)
        parts.append(part(plate_r, levels, i, [len(plate_r) - 1] * c.axial_cells))
    levels = np.r_[
        np.linspace(-hb, 0, c.axial_cells + 1),
        np.linspace(0, h, c.axial_cells + 1)[1:],
        np.linspace(h, 2 * h, c.axial_cells + 1)[1:],
        np.linspace(2 * h, 2 * h + hb, c.axial_cells + 1)[1:],
    ]
    active = (
        [len(bolt_r) - 1] * c.axial_cells
        + [c.shank_radial_cells] * (2 * c.axial_cells)
        + [len(bolt_r) - 1] * c.axial_cells
    )
    parts.append(part(bolt_r, levels, 2, active))

    def face(name, who, layer, top, predicate=lambda b: True):
        p, t, b, rr, ids, es = parts[who]
        selected = [(eid, 2 if top else 1) for eid, it in es[layer] if predicate(b[it])]
        surfaces[name] = selected
        # physical area weights, not averaged nodal stress.
        nodal = {}
        for eid, _ in selected:
            conn = np.array(cells[eid - 1][3:] if top else cells[eid - 1][:3])
            coords = np.asarray(xyz)[conn - 1]
            area = np.linalg.norm(np.cross(coords[1] - coords[0], coords[2] - coords[0])) / 2
            for n in conn:
                nodal[n] = nodal.get(n, 0.0) + area / 3
        physical_face[name] = nodal

    face("PLATE_LOW", 0, c.axial_cells - 1, True)
    face("PLATE_UP", 1, 0, False)
    face("SEAT_LOW", 0, 0, False, lambda b: b < c.plate_radial_cells)
    face("SEAT_UP", 1, c.axial_cells - 1, True, lambda b: b < c.plate_radial_cells)
    face("NUT", 2, c.axial_cells - 1, True, lambda b: b >= c.shank_radial_cells)
    face("HEAD", 2, 3 * c.axial_cells, False, lambda b: b >= c.shank_radial_cells)
    face("CUT", 2, 2 * c.axial_cells - 1, True)
    # Separate physical shank plane away from pretension cut and head transitions.
    face("SHAFT_CHECK", 2, c.axial_cells, True)
    for name, who in (("BASE", 0), ("PULL", 1)):
        _, _, _, rings, ids, _ = parts[who]
        sets[name] = sorted(v for (_, j), v in ids.items() if j in set(rings[-1]))
    a = np.asarray(xyz)
    # Symmetry plane under imposed x translation. This is a full annular mesh.
    sets["SYM"] = np.flatnonzero(np.abs(a[:, 1]) < 1e-10).astype(int) + 1
    # Only use the bolt centre at the outer nut end as weak axial datum.
    sets["ANCHOR"] = [parts[2][4][0, 0]]
    return a, np.asarray(cells, int), np.asarray(mat, int), surfaces, sets, physical_face


def _set(ids):
    ids = list(map(int, ids))
    return [", ".join(map(str, ids[i : i + 12])) for i in range(0, len(ids), 12)]


def deck_for(c):
    xyz, conn, mat, surfaces, sets, weights = geometry(c)
    ref = len(xyz) + 1
    lines = [
        "*HEADING",
        "Civil stationary solid pretension bolt joint",
        "*NODE",
        *[f"{i + 1}, {x:.12g}, {y:.12g}, {z:.12g}" for i, (x, y, z) in enumerate(xyz)],
        f"{ref},0.,0.,{-3 * c.plate_thickness_m:.12g}",
    ]
    for i, name in enumerate(("LOW", "UP", "BOLT")):
        lines.extend(
            [
                f"*ELEMENT, TYPE=C3D6, ELSET={name}",
                *[f"{j + 1}, " + ", ".join(map(str, conn[j])) for j in np.flatnonzero(mat == i)],
            ]
        )
    anchor = sets["ANCHOR"][0]
    lines.extend(
        [
            "*ELEMENT, TYPE=SPRING1, ELSET=DATUM",
            f"{len(conn) + 1}, {anchor}",
            "*SPRING, ELSET=DATUM",
            "3",
            str(DATUM_K),
            "*MATERIAL, NAME=STEEL",
            "*ELASTIC",
            f"{c.young_modulus_pa},{c.poisson_ratio}",
        ]
    )
    for name in ("LOW", "UP", "BOLT"):
        lines.extend([f"*SOLID SECTION, ELSET={name}, MATERIAL=STEEL"])
    for name, ids in sets.items():
        lines.extend([f"*NSET,NSET={name}", *_set(ids)])
    lines.extend(["*NSET,NSET=REF", str(ref)])
    for name, fs in surfaces.items():
        lines.extend([f"*SURFACE,TYPE=ELEMENT,NAME={name}", *[f"{e}, S{s}" for e, s in fs]])
    lines.extend([f"*PRE-TENSION SECTION,SURFACE=CUT,NODE={ref}", "0.,0.,1."])
    for name, mu in (("SEAT", 0.0), ("PLATE", c.friction)):
        lines.extend(
            [
                f"*SURFACE INTERACTION,NAME={name}",
                "*SURFACE BEHAVIOR,PRESSURE-OVERCLOSURE=LINEAR",
                f"{2 * c.young_modulus_pa / c.plate_thickness_m:.12g}",
            ]
        )
        if mu > 0:
            lines.extend(
                ["*FRICTION", f"{mu:.12g}, {c.young_modulus_pa / c.plate_thickness_m:.12g}"]
            )
    for slave, master, law in (
        ("PLATE_UP", "PLATE_LOW", "PLATE"),
        ("SEAT_LOW", "NUT", "SEAT"),
        ("SEAT_UP", "HEAD", "SEAT"),
    ):
        lines.extend(
            [f"*CONTACT PAIR,INTERACTION={law},TYPE=SURFACE TO SURFACE", f"{slave},{master}"]
        )
    lines.extend(["*BOUNDARY", "BASE,1,3,0", "SYM,2,2,0", f"{anchor},1,1,0"])
    for step, d in enumerate((0.0, c.lateral_m)):
        lines.extend(
            [
                "*STEP,NLGEOM=NO,INC=500",
                "*STATIC",
                f"{c.time_step},1.,1e-7,{c.time_step}",
                "*BOUNDARY",
                f"PULL,1,1,{d:.12g}",
            ]
        )
        if step == 0:
            lines.extend(["*CLOAD", f"REF,1,{c.preload_n:.12g}"])
        lines.extend(
            [
                "*NODE FILE,FREQUENCY=1",
                "U,RF",
                "*EL FILE,FREQUENCY=1",
                "S",
                "*CONTACT FILE,FREQUENCY=1",
                "CDISP,CSTRESS",
                "*NODE PRINT,NSET=REF,FREQUENCY=1",
                "U,RF",
                "*SECTION PRINT,SURFACE=SHAFT_CHECK,NAME=SHAFT,FREQUENCYF=1",
                "SOF",
                "*CONTACT PRINT,SLAVE=PLATE_UP,MASTER=PLATE_LOW,FREQUENCY=1",
                "CF",
                "*CONTACT PRINT,SLAVE=SEAT_LOW,MASTER=NUT,FREQUENCY=1",
                "CF",
                "*CONTACT PRINT,SLAVE=SEAT_UP,MASTER=HEAD,FREQUENCY=1",
                "CF",
                "*END STEP",
            ]
        )
    return "\n".join(lines) + "\n", ref


def parse_section_history(data):
    """Read native integrated contact/section vectors, moments, normal forces and areas."""
    import re

    lines = data.splitlines()
    groups = {}
    for i, line in enumerate(lines):
        m = re.fullmatch(r"\s*statistics for surface set (\w+) and time\s+([\d.Ee+-]+)\s*", line)
        if m:
            name, t = m.groups()
        else:
            m = re.fullmatch(
                r"\s*statistics for slave set (\w+), master set (\w+) and time\s+([\d.Ee+-]+)\s*",
                line,
            )
            if not m:
                continue
            name, _, t = m.groups()
        vals = []
        for nextline in lines[i + 1 :]:
            if (
                "statistics for " in nextline
                or "displacements (" in nextline
                or "forces (" in nextline
            ):
                break
            try:
                nums = [float(v) for v in nextline.split()]
            except ValueError:
                continue
            if len(nums) >= 3:
                vals.append(nums)
            if len(vals) == 4:
                break
        if len(vals) != 4 or len(vals[0]) != 6 or len(vals[1]) != 6 or len(vals[-1]) < 3:
            raise ValueError(f"Incomplete native section/contact statistics for {name}")
        groups.setdefault(name, []).append((float(t), *vals[0], *vals[1], *vals[-1][:3]))
    expected = {"SHAFT_CHECK", "PLATE_UP", "SEAT_LOW", "SEAT_UP"}
    if set(groups) != expected:
        raise ValueError(f"Missing native force integration outputs: {expected - set(groups)}")
    t = np.asarray(groups["PLATE_UP"])[:, 0]
    for name, values in groups.items():
        a = np.asarray(values)
        if not np.array_equal(a[:, 0], t) or not np.isfinite(a).all():
            raise ValueError(f"Native force timeline mismatch for {name}")
        groups[name] = a[:, 1:]
    if len(t) < 2 or not np.isclose(t[-1], 2.0) or not np.any(np.isclose(t, 1.0)):
        raise ValueError("Missing preload/lateral step endpoint")
    return t, groups


def exterior(xyz, conn):
    """Surface triangle connectivity of all three initial solid bodies."""
    faces = {}
    for row in conn:
        for face in (
            row[[0, 2, 1]],
            row[[3, 4, 5]],
            row[[0, 1, 4, 3]],
            row[[1, 2, 5, 4]],
            row[[2, 0, 3, 5]],
        ):
            key = tuple(sorted(face))
            if key in faces:
                faces[key] = None
            else:
                faces[key] = face
    triangles = []
    for f in faces.values():
        if f is not None:
            triangles.append(f[:3])
            if len(f) == 4:
                triangles.append(f[[0, 2, 3]])
    tri = np.asarray(triangles) - 1
    normal = np.zeros_like(xyz)
    n = np.cross(xyz[tri[:, 1]] - xyz[tri[:, 0]], xyz[tri[:, 2]] - xyz[tri[:, 0]])
    for i in range(3):
        np.add.at(normal, tri[:, i], n)
    keep = np.unique(tri)
    normal = normal[keep]
    norm = np.linalg.norm(normal, axis=1)
    if np.any(norm <= 0):
        raise ValueError("Invalid initial surface normal")
    return xyz[keep], normal / norm[:, None], tri


def run(c, folder):
    """Execute actual native CalculiX, never an algebraic replacement."""
    from pinneapple_simulation.external_solvers.calculix.native import NativeCase, run_native_case

    deck, _ = deck_for(c)
    return run_native_case(
        NativeCase(deck, "SI", required_fields=("DISP", "FORC", "STRESS", "CONTACT")),
        folder,
        timeout=360,
    )
