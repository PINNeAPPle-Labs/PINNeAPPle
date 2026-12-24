"""Fixed civilian S809 wind-energy laboratory specimen, bounded low-Re native flow reference."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

LIMITATIONS = (
    "Fixed stationary NREL S809 wind-energy specimen in a finite circular numerical laboratory "
    "domain, prescribed uniform outer velocity and no-slip specimen, steady low-Re incompressible "
    "Navier-Stokes Taylor-Hood P2/P1, piecewise-linear published contour. This is a viscous-liquid "
    "numerical laboratory benchmark, NOT high-Re wind-tunnel air, RANS, turbulent separation, "
    "flight/propulsion, rotor performance, optimization, or experimental qualification."
)
SOURCE = "D. M. Somers, NREL/SR-440-6918 (1997), Table 2, https://digital.library.unt.edu/ark:/67531/metadc681921/m1/20/"
# Numeric coordinate facts, transcribed from Table 2. Leading-edge origin added; shared trailing edge.
UPPER = np.array(
    [
        [0, 0],
        [0.00037, 0.00275],
        [0.00575, 0.01166],
        [0.01626, 0.02133],
        [0.03158, 0.03136],
        [0.05147, 0.04143],
        [0.07568, 0.05132],
        [0.10390, 0.06082],
        [0.13580, 0.06972],
        [0.17103, 0.07786],
        [0.20920, 0.08505],
        [0.24987, 0.09113],
        [0.29259, 0.09594],
        [0.33689, 0.09933],
        [0.38223, 0.10109],
        [0.42809, 0.10101],
        [0.47384, 0.09843],
        [0.52005, 0.09237],
        [0.56801, 0.08356],
        [0.61747, 0.07379],
        [0.66718, 0.06403],
        [0.71606, 0.05462],
        [0.76314, 0.04578],
        [0.80756, 0.03761],
        [0.84854, 0.03017],
        [0.88537, 0.02335],
        [0.91763, 0.01694],
        [0.94523, 0.01101],
        [0.96799, 0.00600],
        [0.98528, 0.00245],
        [0.99623, 0.00054],
        [1, 0],
    ]
)
LOWER = np.array(
    [
        [0, 0],
        [0.00140, -0.00498],
        [0.00933, -0.01272],
        [0.02321, -0.02162],
        [0.04223, -0.03144],
        [0.06579, -0.04199],
        [0.09325, -0.05301],
        [0.12397, -0.06408],
        [0.15752, -0.07467],
        [0.19362, -0.08447],
        [0.23175, -0.09326],
        [0.27129, -0.10060],
        [0.31188, -0.10589],
        [0.35328, -0.10866],
        [0.39541, -0.10842],
        [0.43832, -0.10484],
        [0.48234, -0.09756],
        [0.52837, -0.08697],
        [0.57663, -0.07442],
        [0.62649, -0.06112],
        [0.67710, -0.04792],
        [0.72752, -0.03558],
        [0.77668, -0.02466],
        [0.82348, -0.01559],
        [0.86677, -0.00859],
        [0.90545, -0.00370],
        [0.93852, -0.00075],
        [0.96509, 0.00054],
        [0.98446, 0.00065],
        [0.99612, 0.00024],
        [1, 0],
    ]
)
CENTER = np.array([0.45, 0.0])


@dataclass(frozen=True)
class StationarySectionConfig:
    chord_m: float = 0.06
    chamber_radius_chords: float = 5.0
    reynolds: float = 2.0
    kinematic_viscosity_m2_s: float = 0.0015
    density_kg_m3: float = 1000.0
    angular_refinement: int = 1
    radial_cells: int = 12
    radial_grading: float = 2.5

    def validate(self):
        vals = [
            self.chord_m,
            self.chamber_radius_chords,
            self.reynolds,
            self.kinematic_viscosity_m2_s,
            self.density_kg_m3,
            self.radial_grading,
        ]
        if not np.isfinite(vals).all() or not (
            min(vals) > 0
            and 0.02 <= self.chord_m <= 0.12
            and 3 <= self.chamber_radius_chords <= 8
            and 0.2 <= self.reynolds <= 5
            and 0.0005 <= self.kinematic_viscosity_m2_s <= 0.004
            and self.angular_refinement >= 1
            and self.radial_cells >= 4
            and 0.5 <= self.radial_grading <= 4
        ):
            raise ValueError("outside stationary low-Re civilian laboratory scope")


def contour():
    return np.concatenate((UPPER, LOWER[-2:0:-1]))


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def ring_mesh(directions, rad, outer, nr, grading):
    """Body-fitted annular mesh preserving exact piecewise-linear contour; no generic geometry optimization."""
    s = np.expm1(grading * np.linspace(0, 1, nr + 1)) / np.expm1(grading)
    r = rad[None, :] + s[:, None] * (outer - rad[None, :])
    pts = (r[:, :, None] * directions[None, :, :]).reshape(-1, 2)
    na = len(rad)
    tri = []
    for j in range(nr):
        for i in range(na):
            a = j * na + i
            b = j * na + (i + 1) % na
            c = a + na
            d = b + na
            tri.extend(((a, c, d), (a, d, b)))
    tri = np.asarray(tri, int)
    pa, pb, pc = pts[tri].transpose(1, 0, 2)
    sign = _cross(pb - pa, pc - pa)
    if np.any(sign <= 0):
        raise ValueError("invalid body-fitted annular mesh")
    return pts, tri


def mesh_for(c):
    """Constrained Gmsh polygonal mesh; retain every published point including trailing concavity."""
    import gmsh

    c.validate()
    poly = contour() - CENTER
    ref = c.angular_refinement
    hwall = 0.025 / ref
    hfar = c.chamber_radius_chords / c.radial_cells * 1.6
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.option.setNumber("Mesh.RandomSeed", 1)
        gmsh.model.add("fixed_stationary_s809")
        geo = gmsh.model.geo
        inner = [geo.addPoint(float(x), float(y), 0.0, hwall) for x, y in poly]
        body = [geo.addLine(inner[i], inner[(i + 1) % len(inner)]) for i in range(len(inner))]
        theta = 2 * np.pi * np.arange(48 * ref) / (48 * ref)
        outer_pts = c.chamber_radius_chords * np.column_stack((np.cos(theta), np.sin(theta)))
        outer = [geo.addPoint(float(x), float(y), 0.0, hfar) for x, y in outer_pts]
        outer_lines = [
            geo.addLine(outer[i], outer[(i + 1) % len(outer)]) for i in range(len(outer))
        ]
        geo.addPlaneSurface([geo.addCurveLoop(outer_lines), geo.addCurveLoop(body)])
        geo.synchronize()
        dist = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(dist, "CurvesList", body)
        gmsh.model.mesh.field.setNumber(dist, "Sampling", 100)
        th = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(th, "InField", dist)
        gmsh.model.mesh.field.setNumber(th, "SizeMin", hwall)
        gmsh.model.mesh.field.setNumber(th, "SizeMax", hfar)
        gmsh.model.mesh.field.setNumber(th, "DistMin", 0.0)
        gmsh.model.mesh.field.setNumber(th, "DistMax", c.chamber_radius_chords / c.radial_grading)
        gmsh.model.mesh.field.setAsBackgroundMesh(th)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.model.mesh.generate(2)
        tags, xyz, _ = gmsh.model.mesh.getNodes()
        pts = np.round(xyz.reshape(-1, 3)[:, :2], 14)
        order = np.lexsort((pts[:, 1], pts[:, 0]))
        pts = pts[order]
        mapping = {int(k): i for i, k in enumerate(tags[order])}
        typ, _, ele = gmsh.model.mesh.getElements(2)
        if list(typ) != [2]:
            raise ValueError("stationary triangle mesh required")
        tri = np.asarray([mapping[int(i)] for i in ele[0]], int).reshape(-1, 3)
        # Canonically sort each triangle for deterministic archive/replay ordering.
        tri = np.sort(tri, axis=1)
        tri = tri[np.lexsort((tri[:, 2], tri[:, 1], tri[:, 0]))]

        def boundary_nodes(curves):
            # Each individual curve follows original source orientation; collect exact nodes and project onto arclength.
            chain = []
            for tag in curves:
                nd, _, _ = gmsh.model.mesh.getNodes(1, tag, includeBoundary=True)
                chain.extend(mapping[int(n)] for n in nd)
            return np.unique(chain)

        body_ids = boundary_nodes(body)
        outer_ids = boundary_nodes(outer_lines)
        # Body nodes ordered by closest original polygon segment and along-edge coordinate.
        a = poly
        b = np.roll(poly, -1, axis=0)
        edge = b - a
        length = np.linalg.norm(edge, axis=1)
        s = np.r_[0.0, np.cumsum(length[:-1])]
        rel = pts[body_ids, None, :] - a[None, :, :]
        fraction = np.clip(np.sum(rel * edge[None, :, :], axis=2) / length[None, :] ** 2, 0.0, 1.0)
        distance = np.linalg.norm(rel - fraction[:, :, None] * edge[None, :, :], axis=2)
        nearest = np.argmin(distance, axis=1)
        arc = s[nearest] + fraction[np.arange(len(body_ids)), nearest] * length[nearest]
        body_ids = body_ids[np.argsort(arc)]
        outer_ids = outer_ids[np.argsort(np.arctan2(pts[outer_ids, 1], pts[outer_ids, 0]))]
    finally:
        gmsh.finalize()
    if (
        np.max(np.min(np.linalg.norm(poly[:, None, :] - pts[body_ids][None, :, :], axis=2), axis=1))
        > 1e-10
    ):
        raise ValueError("fixed source contour vertex missing")
    return pts, tri, body_ids, outer_ids


def _native(c):
    from skfem import MeshTri

    from pinneapple_simulation.numerical_solvers.taylor_hood import TaylorHood

    pts, tri, body_ids, outer_ids = mesh_for(c)
    mesh = MeshTri(pts.T.copy(), tri.T.copy())
    th = TaylorHood(mesh, nu=1 / c.reynolds)

    def body(x):
        return np.linalg.norm(x, axis=0) < 1.0

    def outer(x):
        return np.linalg.norm(x, axis=0) > 2.0

    bc = [(body, (0.0, 0.0)), (outer, (1.0, 0.0))]
    return pts, tri, body_ids, outer_ids, th, bc


def fields(th, pts, tri, u, p):
    from pinneapple_simulation.numerical_solvers.taylor_hood import TaylorHoodSolution

    sol = TaylorHoodSolution(th, u, p)
    q = pts[tri].mean(axis=1)
    uv = sol.velocity(q)
    pp = sol.pressure(q)
    area = np.abs(_cross(pts[tri[:, 1]] - pts[tri[:, 0]], pts[tri[:, 2]] - pts[tri[:, 0]])) / 2
    # Pressure mean gauge, exact for linear pressure on each triangle.
    pressure = pp - np.average(pp, weights=area)
    return uv, pressure


def solve(c=StationarySectionConfig()):
    pts, tri, body_ids, outer_ids, th, bc = _native(c)
    sol = th.solve(bc, navier_stokes=True, tol=1e-9, max_iter=30, pressure_fixed=True)
    uv, p = fields(th, pts, tri, sol.u, sol.p)
    out = dict(
        points_chord=pts,
        triangles=tri,
        body_node_ids=body_ids,
        outer_node_ids=outer_ids,
        velocity_dofs=sol.u,
        pressure_dofs=sol.p,
        velocity_centres_dimensionless=uv,
        pressure_centres_dimensionless=p,
    )
    audit(c, out)
    return out


def audit(c, r):
    from skfem import Functional
    from skfem.helpers import div, dot, grad, mul

    pts, tri, body_ids, outer_ids, th, bc = _native(c)
    if (
        not np.array_equal(pts, r["points_chord"])
        or not np.array_equal(tri, r["triangles"])
        or not np.array_equal(body_ids, r["body_node_ids"])
        or not np.array_equal(outer_ids, r["outer_node_ids"])
    ):
        raise ValueError("native stationary section geometry mismatch")
    u = np.asarray(r["velocity_dofs"])
    p = np.asarray(r["pressure_dofs"])
    if (
        u.shape != (th.ub.N,)
        or p.shape != (th.pb.N,)
        or not np.isfinite(u).all()
        or not np.isfinite(p).all()
        or abs(p[0]) > 1e-10
    ):
        raise ValueError("native velocity/pressure gauge mismatch")
    fixed, values = th._dirichlet(bc)
    bc_error = np.max(np.abs(u[fixed] - values[fixed]))
    uv, pressure = fields(th, pts, tri, u, p)
    if not np.allclose(
        uv, r["velocity_centres_dimensionless"], rtol=1e-9, atol=1e-9
    ) or not np.allclose(pressure, r["pressure_centres_dimensionless"], rtol=1e-9, atol=1e-9):
        raise ValueError("native sample field mismatch")
    _, conv = th._convection(u, jacobian=False)
    visc = th.K @ u
    pres = th.B.T @ p
    res = visc + conv + pres
    free = np.setdiff1d(np.arange(len(u)), fixed)
    scale = max(
        np.linalg.norm(visc[free]) + np.linalg.norm(conv[free]) + np.linalg.norm(pres[free]), 1e-12
    )
    momentum = np.linalg.norm(res[free]) / scale
    weak_div = np.linalg.norm(th.B @ u)
    U = th.ub.interpolate(u)

    @Functional
    def strong_div(w):
        return div(w["velocity_field"]) ** 2

    @Functional
    def convwork(w):
        return dot(mul(grad(w["velocity_field"]), w["velocity_field"]), w["velocity_field"])

    strong = float(np.sqrt(strong_div.assemble(th.ub, velocity_field=U)))
    conv_energy = float(convwork.assemble(th.ub, velocity_field=U))
    boundary_work = float(u[fixed] @ res[fixed])
    diss = float(u @ visc)
    energy = abs(boundary_work - diss - conv_energy) / max(abs(boundary_work), diss, 1e-12)
    # Prescribed constant outer velocity and stationary inner wall: exact net geometric boundary flux.
    outer = pts[outer_ids]
    edges = np.roll(outer, -1, axis=0) - outer
    net_flux = float(np.sum(edges[:, 1]))
    if max(momentum, weak_div, bc_error, energy, abs(net_flux)) > 1e-7:
        raise ValueError(
            "native stationary low-Re momentum/continuity/energy/boundary screen failed"
        )
    return {
        "momentum_relative": float(momentum),
        "weak_divergence": float(weak_div),
        "strong_divergence_l2": strong,
        "boundary_velocity_error": float(bc_error),
        "energy_relative": float(energy),
        "net_boundary_flux_dimensionless": net_flux,
        "viscous_dissipation_dimensionless": diss,
        "max_speed_ratio": float(np.linalg.norm(uv, axis=1).max()),
        "pressure_span_dimensionless": float(np.ptp(pressure)),
        "elements": len(tri),
        "velocity_dofs": len(u),
        "pressure_dofs": len(p),
        "reynolds": c.reynolds,
    }


def couette_limit(n_theta, nr):
    """Independent bounded circular annular creeping Couette analytical velocity benchmark."""
    from skfem import MeshTri

    from pinneapple_simulation.numerical_solvers.taylor_hood import TaylorHood

    theta = 2 * np.pi * np.arange(n_theta) / n_theta
    dirs = np.column_stack((np.cos(theta), np.sin(theta)))
    pts, tri = ring_mesh(dirs, np.ones(n_theta), 3.0, nr, 1.0)
    th = TaylorHood(MeshTri(pts.T.copy(), tri.T.copy()), nu=1.0)

    def exact(x):
        rad = np.hypot(*x)
        # inner stationary r=1, outer angular speed 1/3, u_theta(3)=1.
        mag = 3 / 8 * (rad - 1 / rad)
        return np.vstack((-mag * x[1] / rad, mag * x[0] / rad))

    sol = th.solve(
        [
            (lambda x: np.linalg.norm(x, axis=0) < 1.5, (0.0, 0.0)),
            (lambda x: np.linalg.norm(x, axis=0) > 2.0, exact),
        ],
        navier_stokes=False,
        pressure_fixed=True,
    )
    q = pts[tri].mean(axis=1)
    v = sol.velocity(q)
    ref = exact(q.T).T
    area = np.abs(_cross(pts[tri[:, 1]] - pts[tri[:, 0]], pts[tri[:, 2]] - pts[tri[:, 0]])) / 2
    return float(np.sqrt(np.sum(area[:, None] * (v - ref) ** 2) / np.sum(area[:, None] * ref**2)))


def prepare_stationary_rans(folder):
    """Prepare, do not run, one fixed public civilian S809 laboratory comparison at Re=1e6.
    Existing OpenFOAM/gmsh adapter required; fully turbulent wall treatment differs from free transition.
    Not a validation result or substitute for low-Re native evidence.
    """
    from pinneapple_simulation.numerical_solvers import airfoil2d

    if not airfoil2d.foam_available():
        raise RuntimeError("OpenFOAM unavailable; no RANS case or result claimed")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    loop = contour()
    airfoil2d.write_case_2d(
        str(folder), speed=15.0, alpha_deg=0.0, nu=1.5e-5, rho=1.225, iterations=1200
    )
    return airfoil2d.write_mesh(str(folder), loop)
