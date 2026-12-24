"""Civil stationary laboratory hollow building member under distributed gravity load.

This independent reference deliberately does not model aircraft, flight loads,
or any aerospace structural qualification. Uses the existing incompatible-mode
3D hexahedral linear elasticity implementation, not a beam element.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .solid_fem import HexMesh, SolidFEM, box_mesh, von_mises

LIMITATIONS = (
    "Stationary rectangular hollow building/shelving test coupon, ideal rigid clamp, "
    "homogeneous isotropic small-strain elasticity and uniform distributed downward load. "
    "No airframe or flight loading, welds, buckling, plasticity, fatigue, adhesive joints, "
    "structural safety rating or experimental material calibration. Nodal stresses are "
    "extrapolated/averaged; clamp-edge peaks can be mesh sensitive."
)


@dataclass(frozen=True)
class BuildingBoxConfig:
    length_m: float = 1.6
    width_m: float = 0.12
    height_m: float = 0.16
    wall_m: float = 0.008
    young_pa: float = 70e9
    poisson: float = 0.30
    distributed_load_n_m: float = 300.0
    longitudinal: int = 12
    wall_cells: int = 1
    web_cells: int = 4

    def validate(self):
        vals = [
            self.length_m,
            self.width_m,
            self.height_m,
            self.wall_m,
            self.young_pa,
            self.poisson,
            self.distributed_load_n_m,
        ]
        if not np.all(np.isfinite(vals)) or min(vals) <= 0:
            raise ValueError("positive finite civil coupon configuration required")
        if not (
            self.length_m >= 6 * max(self.width_m, self.height_m)
            and self.wall_m < min(self.width_m, self.height_m) / 4
            and self.poisson < 0.45
            and self.distributed_load_n_m <= 2000
        ):
            raise ValueError("unsupported stationary slender elastic coupon")
        if not all(
            isinstance(v, int) and 1 <= v <= 120
            for v in (self.longitudinal, self.wall_cells, self.web_cells)
        ):
            raise ValueError("unsupported mesh resolution")


def section(c):
    c.validate()
    b, h, t = c.width_m, c.height_m, c.wall_m
    area = b * h - (b - 2 * t) * (h - 2 * t)
    inertia = (b * h**3 - (b - 2 * t) * (h - 2 * t) ** 3) / 12
    return area, inertia


def beam_limit(c):
    """Slender Euler-Bernoulli cantilever under uniform transverse line force."""
    a, i = section(c)
    return {
        "area_m2": a,
        "inertia_m4": i,
        "tip_deflection_m": c.distributed_load_n_m * c.length_m**4 / (8 * c.young_pa * i),
        "reaction_n": c.distributed_load_n_m * c.length_m,
        "root_moment_nm": c.distributed_load_n_m * c.length_m**2 / 2,
    }


def mesh(c):
    c.validate()
    n = c.wall_cells
    m = c.web_cells
    k = 2 * n + m

    def axis(span):
        return np.r_[
            np.linspace(-span / 2, -span / 2 + c.wall_m, n + 1)[:-1],
            np.linspace(-span / 2 + c.wall_m, span / 2 - c.wall_m, m + 1)[:-1],
            np.linspace(span / 2 - c.wall_m, span / 2, n + 1),
        ]

    raw = box_mesh(c.length_m, c.width_m, c.height_m, c.longitudinal, k, k)
    x, y, z = np.meshgrid(
        np.linspace(0, c.length_m, c.longitudinal + 1),
        axis(c.width_m),
        axis(c.height_m),
        indexing="ij",
    )
    nodes = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    e = raw.elements
    center = nodes[e].mean(axis=1)
    material = (np.abs(center[:, 1]) > c.width_m / 2 - c.wall_m) | (
        np.abs(center[:, 2]) > c.height_m / 2 - c.wall_m
    )
    e = e[material]
    used, remap = np.unique(e, return_inverse=True)
    return HexMesh(nodes[used], remap.reshape(-1, 8), size=raw.size)


def setup(c):
    g = mesh(c)
    fem = SolidFEM(g, E=c.young_pa, nu=c.poisson, incompatible=True)
    fem.fix(g.nodes_on(x=0.0))
    area, _ = section(c)
    fem.load_body([0.0, 0.0, -c.distributed_load_n_m / area])
    return fem


def solve(c):
    fem = setup(c)
    r = fem.solve()
    return {
        "nodes_m": r.mesh.nodes,
        "elements": r.mesh.elements,
        "displacement_m": r.u,
        "stress_pa": r.stress,
        "reaction_n": r.reactions,
        "load_n": fem._f.reshape(-1, 3),
        "surface_quads": r.mesh.boundary_faces(),
    }


def audit(c, r):
    """Reconstruct FE weak force and strain energy from archived displacement.

    Global force/moment, material volume and applied line load are additionally
    compared with independent closed-form section/integration identities.
    """
    fem = setup(c)
    g = fem.mesh
    if not all(
        np.array_equal(r[key], val)
        for key, val in (
            ("nodes_m", g.nodes),
            ("elements", g.elements),
            ("surface_quads", g.boundary_faces()),
        )
    ):
        raise ValueError("native geometry mismatch")
    u, s, react, load = [
        np.asarray(r[key]) for key in ("displacement_m", "stress_pa", "reaction_n", "load_n")
    ]
    if (
        u.shape != g.nodes.shape
        or react.shape != u.shape
        or load.shape != u.shape
        or s.shape != (len(u), 6)
        or not all(np.isfinite(a).all() for a in (u, s, react, load))
    ):
        raise ValueError("invalid native fields")
    f = fem._f.reshape(-1, 3)
    ref = beam_limit(c)
    force = ref["reaction_n"]
    moment = ref["root_moment_nm"]
    fixed = np.isclose(g.nodes[:, 0], 0)
    ke, _, _, _, _, _, _ = fem._element_matrices()
    eu = u[g.elements].reshape(-1, 24)
    fe = np.einsum("mij,mj->mi", ke, eu).reshape(-1, 8, 3)
    assembled = np.zeros_like(u)
    np.add.at(assembled, g.elements, fe)
    residual = assembled - f
    total = react.copy()
    total[~fixed] = 0
    volume = np.sum(np.prod(np.ptp(g.nodes[g.elements], axis=1), axis=1))
    energy = 0.5 * np.sum(eu * fe.reshape(-1, 24))
    work = 0.5 * np.sum(f * u)
    # Replay the constitutive nodal extrapolation against a fresh native solve;
    # not an independent discretization nor a physical test.
    replay = fem.solve()
    metrics = {
        "volume_relative": float(
            abs(volume - ref["area_m2"] * c.length_m) / (ref["area_m2"] * c.length_m)
        ),
        "load_relative": float(
            max(np.linalg.norm(f - load), np.linalg.norm(f.sum(0) - [0, 0, -force])) / force
        ),
        "force_relative": float(np.linalg.norm((total + f).sum(0)) / force),
        "moment_relative": float(np.linalg.norm(np.cross(g.nodes, total + f).sum(0)) / moment),
        "weak_free_relative": float(np.linalg.norm(residual[~fixed]) / force),
        "reaction_replay_relative": float(np.linalg.norm(residual - react) / force),
        "clamp_error_m": float(np.max(np.abs(u[fixed]))),
        "energy_relative": float(abs(energy - work) / max(abs(energy), abs(work), 1e-30)),
        "stress_replay_relative": float(
            np.linalg.norm(s - replay.stress) / max(np.linalg.norm(replay.stress), 1e-30)
        ),
        "tip_deflection_m": float(-np.mean(u[np.isclose(g.nodes[:, 0], c.length_m), 2])),
        "peak_vm_pa": float(von_mises(s).max()),
        "strain_energy_j": float(energy),
    }
    metrics["beam_tip_relative_error"] = abs(
        metrics["tip_deflection_m"] / ref["tip_deflection_m"] - 1.0
    )
    if (
        max(
            metrics[k]
            for k in (
                "volume_relative",
                "load_relative",
                "force_relative",
                "moment_relative",
                "weak_free_relative",
                "reaction_replay_relative",
                "clamp_error_m",
                "energy_relative",
                "stress_replay_relative",
            )
        )
        > 1e-6
    ):
        raise ValueError("native building coupon conservation/replay failed")
    if (
        metrics["tip_deflection_m"] <= 0
        or energy <= 0
        or np.max(np.linalg.norm(u, axis=1)) / c.length_m > 0.02
    ):
        raise ValueError("outside small deformation scope")
    return metrics
