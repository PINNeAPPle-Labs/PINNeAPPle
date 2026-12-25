"""Civil passenger-car A-arm thermal-free linear elastic cyclic coupon.

Conforming CAD tetrahedra for a planar two-leg control-arm material test with
three cylindrical bores and constant thickness. Prescribed fully reversed
laboratory forces; illustrative cumulative stress-life index, not service life.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from .solid_fem import elasticity_matrix, von_mises
from .tet_fem import TetMesh, gmsh_mesh

LIMITATIONS = (
    "Civil passenger-car control-arm laboratory elastic coupon: two solid legs, three lugs/bores, "
    "constant thickness, ideal fixed inner pivot bores, uniform distal bore traction and two "
    "prescribed fully reversed proportional laboratory load blocks. Linear static FEA; no "
    "bushings, bearing contact, actual suspension kinematics, dynamics, welds, casting defects, "
    "mean stress, multiaxial fatigue criterion qualification, crack growth, plasticity or fatigue "
    "life/safety guarantee. Illustrative Basquin/Miner mathematical index only, no measured S-N "
    "curve or material certification. Local stress near ideal restraints remains mesh sensitive."
)


@dataclass(frozen=True)
class CivilArmConfig:
    length_m: float = 0.27
    pivot_spacing_m: float = 0.18
    leg_width_m: float = 0.037
    thickness_m: float = 0.020
    lug_radius_m: float = 0.027
    bore_radius_m: float = 0.011
    young_pa: float = 200e9
    poisson: float = 0.29
    vertical_n: float = 280.0
    lateral_n: float = 170.0
    axial_n: float = 100.0
    cycles1: float = 2e4
    cycles2: float = 5e4
    fatigue_coeff_pa: float = 550e6
    fatigue_exponent: float = -0.12
    mesh_size_m: float = 0.009

    def validate(self):
        if not np.isfinite(list(self.__dict__.values())).all():
            raise ValueError("finite civil lab material inputs required")
        if not (
            0.20 <= self.length_m <= 0.35
            and 0.12 <= self.pivot_spacing_m <= 0.26
            and 0.025 <= self.leg_width_m <= 0.05
            and 0.014 <= self.thickness_m <= 0.035
            and 0.022 <= self.lug_radius_m <= 0.04
            and 0.007 <= self.bore_radius_m < 0.55 * self.lug_radius_m
            and self.leg_width_m < 2 * self.lug_radius_m
            and 80e9 <= self.young_pa <= 230e9
            and 0.20 <= self.poisson <= 0.36
            and 0 < self.vertical_n <= 550
            and 0 <= self.lateral_n <= 350
            and 0 <= self.axial_n <= 250
            and min(self.cycles1, self.cycles2) >= 0
            and 300e6 <= self.fatigue_coeff_pa <= 900e6
            and -0.20 <= self.fatigue_exponent <= -0.08
            and 0.003 <= self.mesh_size_m <= 0.016
        ):
            raise ValueError("outside illustrative small elastic civil laboratory domain")


def centers(c):
    return np.array(
        [[0.0, -c.pivot_spacing_m / 2], [0.0, c.pivot_spacing_m / 2], [c.length_m, 0.0]]
    )


def cad_mesh(c, *, beam=False, order=1):
    c.validate()
    if order not in (1, 2):
        raise ValueError("Only linear or quadratic tetrahedral mesh order is supported")
    volume = {}

    def build(g):
        occ = g.model.occ
        h = c.thickness_m
        if beam:
            tag = occ.addBox(0.0, -c.leg_width_m / 2, -h / 2, c.length_m, c.leg_width_m, h)
            occ.synchronize()
            volume["cad"] = occ.getMass(3, tag)
            return tag
        cent = centers(c)
        tags = []
        for x, y in cent:
            tags.append(occ.addCylinder(x, y, -h / 2, 0, 0, h, c.lug_radius_m))
        for a in cent[:2]:
            b = cent[2]
            v = (b - a) / np.linalg.norm(b - a)
            n = np.array([-v[1], v[0]]) * c.leg_width_m / 2
            outline = np.array([a - n, b - n, b + n, a + n])
            pts = [occ.addPoint(x, y, -h / 2) for x, y in outline]
            lines = [occ.addLine(pts[i], pts[(i + 1) % 4]) for i in range(4)]
            surf = occ.addPlaneSurface([occ.addWire(lines)])
            ext = occ.extrude([(2, surf)], 0, 0, h)
            tags.extend([t for d, t in ext if d == 3])
        fused, _ = occ.fuse([(3, tags[0])], [(3, t) for t in tags[1:]])
        tools = [(3, occ.addCylinder(x, y, -h, 0, 0, 2 * h, c.bore_radius_m)) for x, y in cent]
        cut, _ = occ.cut(fused, tools)
        occ.synchronize()
        solids = [t for d, t in cut if d == 3]
        if len(solids) != 1:
            raise ValueError("control arm CAD must form one connected solid")
        volume["cad"] = occ.getMass(3, solids[0])
        return solids[0]

    mesh = gmsh_mesh(build, size=c.mesh_size_m, order=order, optimize=False, threads=1)
    return mesh, float(volume["cad"])


def parts(c, nodes, tets, *, beam=False):
    mesh = TetMesh(nodes, tets, 1)
    ti, fi = mesh.boundary_faces()
    faces = mesh.face_nodes(ti, fi)
    p = nodes[faces]
    area = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    if beam:
        masks = [
            np.all(np.isclose(p[:, :, 0], 0.0, atol=1e-9), axis=1),
            np.zeros(len(faces), bool),
            np.all(np.isclose(p[:, :, 0], c.length_m, atol=1e-9), axis=1),
        ]
    else:
        masks = []
        for ctr in centers(c):
            radial = np.linalg.norm(p[:, :, :2] - ctr[None, None, :], axis=2)
            masks.append(
                np.all(abs(radial - c.bore_radius_m) < 1e-7, axis=1)
                & (np.ptp(p[:, :, 2], axis=1) > 1e-10)
            )
    if not np.any(masks[0]) or not np.any(masks[2]) or (not beam and not np.any(masks[1])):
        raise ValueError("unresolved CAD bore/support/load face")
    fixed = np.unique(faces[masks[0] | masks[1]])
    loaded = faces[masks[2]]
    loaded_area = area[masks[2]]
    group = np.zeros(len(faces), int)
    for idx, mask in enumerate(masks):
        group[mask] = idx + 1
    return faces, group, area, fixed, loaded, loaded_area


def assembly(c, nodes, tets, *, beam=False):
    x = nodes[tets]
    jac = np.transpose(x[:, 1:] - x[:, 0, None, :], (0, 2, 1))
    det = np.linalg.det(jac)
    if np.any(det <= 0):
        raise ValueError("inverted native tetrahedron")
    volume = det / 6
    ref = np.array([[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    grad = np.einsum("ai,mij->maj", ref, np.linalg.inv(jac))
    B = np.zeros((len(tets), 6, 12))
    for i in range(3):
        B[:, i, i::3] = grad[:, :, i]
    for k, (i, j) in enumerate(((0, 1), (1, 2), (2, 0)), start=3):
        B[:, k, i::3] = grad[:, :, j]
        B[:, k, j::3] = grad[:, :, i]
    D = elasticity_matrix(c.young_pa, c.poisson)
    ke = np.einsum("mki,kl,mlj,m->mij", B, D, B, volume, optimize=True)
    dof = (3 * tets[:, :, None] + np.arange(3)).reshape(-1, 12)
    k = coo_matrix(
        (ke.ravel(), (np.repeat(dof, 12, axis=1).ravel(), np.tile(dof, (1, 12)).ravel())),
        shape=(3 * len(nodes), 3 * len(nodes)),
    ).tocsr()
    faces, group, area, fixed, loaded, loaded_area = parts(c, nodes, tets, beam=beam)
    # Consistent uniform traction on distal bore; no bearing/contact mechanics.
    vectors = np.array([[0.0, 0.0, c.vertical_n], [c.axial_n, c.lateral_n, 0.3 * c.vertical_n]])
    if beam:
        vectors = np.array([[0.0, 0.0, c.vertical_n], [0.0, 0.0, 0.5 * c.vertical_n]])
    force = np.zeros((2, len(nodes), 3))
    for i, vec in enumerate(vectors):
        fface = loaded_area[:, None] * vec[None, :] / (3 * loaded_area.sum())
        np.add.at(force[i], loaded, np.broadcast_to(fface[:, None, :], (len(loaded), 3, 3)))
    fdof = (fixed[:, None] * 3 + np.arange(3)).ravel()
    return k, B, D, volume, force, fdof, faces, group, area, loaded, loaded_area, vectors


def damage(c, stress):
    amp = von_mises(stress)
    # For each fully reversed proportional stress block, VM of half tensor
    # range equals VM of solved amplitude tensor. Pure illustrative Basquin
    # equation, no calibrated S-N or endurance limit and no life claim.
    counts = np.array([c.cycles1, c.cycles2])[:, None]
    contrib = 2 * counts * (amp / c.fatigue_coeff_pa) ** (-1 / c.fatigue_exponent)
    return amp, contrib, contrib.sum(0)


def solve(c, *, beam=False):
    mesh, cad_volume = cad_mesh(c, beam=beam)
    nodes, tets = mesh.nodes, mesh.tets
    k, B, D, volume, force, fixed, faces, group, area, loaded, loaded_area, vectors = assembly(
        c, nodes, tets, beam=beam
    )
    free = np.setdiff1d(np.arange(3 * len(nodes)), fixed)
    lu = splu(k[free][:, free].tocsc())
    u = np.zeros((2, 3 * len(nodes)))
    for i in range(2):
        u[i, free] = lu.solve(force[i].ravel()[free])
    u = u.reshape(2, -1, 3)
    strain = np.einsum("mij,amj->ami", B, u[:, tets].reshape(2, len(tets), 12))
    stress = strain @ D.T
    amp, blocks, index = damage(c, stress)
    return {
        "nodes_m": nodes,
        "elements": tets,
        "cad_volume_m3": np.array(cad_volume),
        "tet_volume_m3": volume,
        "boundary_triangles": faces,
        "boundary_group": group,
        "fixed_dofs": fixed,
        "applied_force_n": force,
        "displacement_m": u,
        "strain": strain,
        "stress_pa": stress,
        "equivalent_amplitude_pa": amp,
        "block_damage_index": blocks,
        "cumulative_index": index,
        "reaction_n": np.array(
            [(k @ u[i].ravel() - force[i].ravel()).reshape(-1, 3) for i in range(2)]
        ),
    }


def audit(c, r, *, beam=False):
    nodes = np.asarray(r["nodes_m"])
    tets = np.asarray(r["elements"])
    k, B, D, vol, force, fixed, faces, group, area, loaded, loaded_area, vectors = assembly(
        c, nodes, tets, beam=beam
    )
    for key, value in (
        ("tet_volume_m3", vol),
        ("boundary_triangles", faces),
        ("boundary_group", group),
        ("fixed_dofs", fixed),
        ("applied_force_n", force),
    ):
        if not np.array_equal(r[key], value):
            raise ValueError("native control-arm archive geometry/load mismatch")
    u = np.asarray(r["displacement_m"])
    if u.shape != (2, len(nodes), 3) or not np.isfinite(u).all():
        raise ValueError("invalid displacement")
    strain = np.einsum("mij,amj->ami", B, u[:, tets].reshape(2, len(tets), 12))
    stress = strain @ D.T
    amp, blocks, index = damage(c, stress)
    for key, value in (
        ("strain", strain),
        ("stress_pa", stress),
        ("equivalent_amplitude_pa", amp),
        ("block_damage_index", blocks),
        ("cumulative_index", index),
    ):
        if not np.allclose(r[key], value, rtol=1e-10, atol=1e-11):
            raise ValueError("native constitutive or cycle index replay mismatch")
    free = np.setdiff1d(np.arange(3 * len(nodes)), fixed)
    diagnostics = []
    for i in range(2):
        residual = k @ u[i].ravel() - force[i].ravel()
        if not np.allclose(residual.reshape(-1, 3), r["reaction_n"][i], atol=1e-8, rtol=1e-8):
            raise ValueError("native reaction mismatch")
        fscale = np.linalg.norm(vectors[i])
        support = np.zeros_like(residual)
        support[fixed] = residual[fixed]
        total = support.reshape(-1, 3) + force[i]
        energy = 0.5 * np.sum(np.einsum("mi,mi->m", strain[i], stress[i]) * vol)
        work = 0.5 * np.sum(force[i] * u[i])
        diagnostics.append(
            (
                np.linalg.norm(total.sum(0)) / fscale,
                np.linalg.norm(np.cross(nodes, total).sum(0)) / (fscale * c.length_m),
                np.linalg.norm(residual[free]) / fscale,
                abs(energy - work) / max(abs(energy), 1e-30),
            )
        )
    diag = np.array(diagnostics)
    cad = float(r["cad_volume_m3"])
    expected_area = (
        c.leg_width_m * c.thickness_m if beam else 2 * np.pi * c.bore_radius_m * c.thickness_m
    )
    area_actual = [area[group == i].sum() for i in ((1, 3) if beam else (1, 2, 3))]
    # Distal load-point mean field over actually loaded surface with same
    # consistent area weights; not arbitrary single nodal displacement.
    tip = float(np.sum(u[0, loaded, 2].mean(1) * loaded_area) / loaded_area.sum())
    metrics = {
        "cad_volume_relative": float(abs(vol.sum() - cad) / cad),
        "bore_or_beam_area_relative": float(
            max(abs(a - expected_area) / expected_area for a in area_actual)
        ),
        "force_relative": float(diag[:, 0].max()),
        "moment_relative": float(diag[:, 1].max()),
        "weak_relative": float(diag[:, 2].max()),
        "energy_relative": float(diag[:, 3].max()),
        "constraint_error_m": float(np.max(abs(u.reshape(2, -1)[:, fixed]))),
        "loaded_mean_displacement_m": tip,
        "maximum_amplitude_pa": float(amp.max()),
        "max_illustrative_index": float(index.max()),
        "volume_weighted_index": float(vol @ index / vol.sum()),
    }
    if (
        max(
            metrics[k]
            for k in (
                "force_relative",
                "moment_relative",
                "weak_relative",
                "energy_relative",
                "constraint_error_m",
            )
        )
        > 1e-7
    ):
        raise ValueError("native arm force/energy screen failed")
    if (
        metrics["cad_volume_relative"] > 0.05
        or metrics["bore_or_beam_area_relative"] > 0.08
        or tip <= 0
        or np.max(abs(strain)) > 0.005
    ):
        raise ValueError("mesh geometry or linear elastic laboratory envelope failed")
    if beam:
        inertia = c.leg_width_m * c.thickness_m**3 / 12
        exact = c.vertical_n * c.length_m**3 / (3 * c.young_pa * inertia)
        metrics["beam_tip_relative_error"] = float(abs(tip / exact - 1))
        metrics["beam_exact_tip_m"] = float(exact)
    return metrics
