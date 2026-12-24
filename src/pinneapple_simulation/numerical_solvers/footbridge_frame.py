"""Civil pedestrian bridge: 3D elastic frame static/modal reference, not structural certification."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh, spsolve

G0 = 9.80665
LIMITATIONS = (
    "Synthetic ordinary pedestrian bridge, linear 3D Euler-Bernoulli frame centre-lines, "
    "two longitudinal steel I girders with rigid-connected transverse I crossbeams and noncomposite "
    "deck represented by distributed mass and tributary gravity/service load. Pin/roller translational "
    "supports at girder centre-lines. No local plate/connection/warping, torsional buckling, nonlinear "
    "strength, fatigue, crowd excitation, damping, dynamic load or code compliance certification."
)


@dataclass(frozen=True)
class FootbridgeConfig:
    span_m: float = 24.0
    deck_width_m: float = 2.5
    girder_spacing_m: float = 1.9
    girder_height_m: float = 0.85
    girder_flange_width_m: float = 0.30
    girder_flange_thickness_m: float = 0.022
    girder_web_thickness_m: float = 0.012
    cross_height_m: float = 0.32
    cross_flange_width_m: float = 0.16
    cross_flange_thickness_m: float = 0.012
    cross_web_thickness_m: float = 0.008
    deck_mass_kg_m2: float = 240.0
    pedestrian_pressure_pa: float = 1800.0
    load_imbalance: float = 0.08
    young_pa: float = 210e9
    poisson: float = 0.3
    density_kg_m3: float = 7850.0
    bays: int = 8
    elements_per_bay: int = 2

    def validate(self):
        vals = [
            self.span_m,
            self.deck_width_m,
            self.girder_spacing_m,
            self.girder_height_m,
            self.girder_flange_width_m,
            self.girder_flange_thickness_m,
            self.girder_web_thickness_m,
            self.cross_height_m,
            self.cross_flange_width_m,
            self.cross_flange_thickness_m,
            self.cross_web_thickness_m,
            self.deck_mass_kg_m2,
            self.pedestrian_pressure_pa,
            self.young_pa,
            self.density_kg_m3,
        ]
        if (
            not np.isfinite(vals).all()
            or min(vals) <= 0
            or not (
                self.girder_spacing_m < self.deck_width_m
                and 0 <= self.load_imbalance <= 0.25
                and 0 < self.poisson < 0.49
                and self.bays >= 2
                and self.elements_per_bay >= 1
            )
        ):
            raise ValueError("invalid civil frame geometry, material or load domain")
        i_section(
            self.girder_height_m,
            self.girder_flange_width_m,
            self.girder_flange_thickness_m,
            self.girder_web_thickness_m,
        )
        i_section(
            self.cross_height_m,
            self.cross_flange_width_m,
            self.cross_flange_thickness_m,
            self.cross_web_thickness_m,
        )


def i_section(h, b, tf, tw):
    if not 0 < 2 * tf < h or not 0 < tw < b:
        raise ValueError("invalid I section")
    hw = h - 2 * tf
    A = 2 * b * tf + hw * tw
    Iy = 2 * (b * tf**3 / 12 + b * tf * (h / 2 - tf / 2) ** 2) + tw * hw**3 / 12
    Iz = 2 * tf * b**3 / 12 + hw * tw**3 / 12
    # Thin-walled Saint-Venant torsion, no warping.
    J = (2 * b * tf**3 + hw * tw**3) / 3
    return np.array([A, Iy, Iz, J])


def frame_geometry(c):
    c.validate()
    n = c.bays * c.elements_per_bay
    x = np.linspace(0, c.span_m, n + 1)
    nodes = np.column_stack(
        (
            np.tile(x, 2),
            np.repeat([-c.girder_spacing_m / 2, c.girder_spacing_m / 2], n + 1),
            np.zeros(2 * (n + 1)),
        )
    )
    elements = []
    group = []
    for offset in (0, n + 1):
        for j in range(n):
            elements.append((offset + j, offset + j + 1))
            group.append(0)
    for j in range(0, n + 1, c.elements_per_bay):
        elements.append((j, j + n + 1))
        group.append(1)
    return nodes, np.asarray(elements, int), np.asarray(group, int)


def matrices(length, section, E, G, rho, line_mass_extra=0.0):
    A, Iy, Iz, J = section
    L = length
    K = np.zeros((12, 12))
    M = np.zeros_like(K)
    # Local axial x and torsion around x.
    for ids, k, m in (
        ([0, 6], E * A / L, (rho * A + line_mass_extra) * L / 6),
        ([3, 9], G * J / L, rho * (Iy + Iz) * L / 6),
    ):
        K[np.ix_(ids, ids)] = k * np.array([[1, -1], [-1, 1]])
        M[np.ix_(ids, ids)] = m * np.array([[2, 1], [1, 2]])
    bend = np.array(
        [
            [12, 6 * L, -12, 6 * L],
            [6 * L, 4 * L * L, -6 * L, 2 * L * L],
            [-12, -6 * L, 12, -6 * L],
            [6 * L, 2 * L * L, -6 * L, 4 * L * L],
        ]
    )
    mass = np.array(
        [
            [156, 22 * L, 54, -13 * L],
            [22 * L, 4 * L * L, 13 * L, -3 * L * L],
            [54, 13 * L, 156, -22 * L],
            [-13 * L, -3 * L * L, -22 * L, 4 * L * L],
        ]
    )
    for ids, inertia, sign in (
        ([1, 5, 7, 11], Iz, np.ones(4)),
        ([2, 4, 8, 10], Iy, np.array([1, -1, 1, -1])),
    ):
        S = np.outer(sign, sign)
        K[np.ix_(ids, ids)] = E * inertia / L**3 * bend * S
        M[np.ix_(ids, ids)] = (rho * A + line_mass_extra) * L / 420 * mass * S
    return K, M


def element_transform(a, b):
    vec = b - a
    L = np.linalg.norm(vec)
    ex = vec / L
    ez = np.array([0.0, 0.0, 1.0])
    ey = np.cross(ez, ex)
    ey /= np.linalg.norm(ey)
    ez = np.cross(ex, ey)
    R = np.vstack((ex, ey, ez))
    T = np.kron(np.eye(4), R)
    return L, T


def element_load(qz, L):
    # Consistent equivalent load for local downward z line traction, ry=-w'.
    f = np.zeros(12)
    f[[2, 4, 8, 10]] = qz * np.array([L / 2, -L * L / 12, L / 2, L * L / 12])
    return f


def assemble(c):
    nodes, edges, group = frame_geometry(c)
    sections = [
        i_section(
            c.girder_height_m,
            c.girder_flange_width_m,
            c.girder_flange_thickness_m,
            c.girder_web_thickness_m,
        ),
        i_section(
            c.cross_height_m,
            c.cross_flange_width_m,
            c.cross_flange_thickness_m,
            c.cross_web_thickness_m,
        ),
    ]
    G = c.young_pa / (2 * (1 + c.poisson))
    ndof = 6 * len(nodes)
    kk = []
    mm = []
    rows = []
    cols = []
    force = np.zeros(ndof)
    elem_load = []
    for (a, b), g in zip(edges, group, strict=True):
        L, T = element_transform(nodes[a], nodes[b])
        sec = sections[g]
        extra = c.deck_mass_kg_m2 * c.deck_width_m / 2 if g == 0 else 0.0
        K, M = matrices(L, sec, c.young_pa, G, c.density_kg_m3, extra)
        # The transverse service load imbalance is a prescribed tributary split, preserving total load.
        live = (
            c.pedestrian_pressure_pa
            * c.deck_width_m
            / 2
            * (1 + c.load_imbalance * np.sign(nodes[a, 1]))
            if g == 0
            else 0.0
        )
        q = -(G0 * (c.density_kg_m3 * sec[0] + extra) + live)
        f = T.T @ element_load(q, L)
        ids = np.r_[np.arange(6 * a, 6 * a + 6), np.arange(6 * b, 6 * b + 6)]
        rows.append(np.repeat(ids, 12))
        cols.append(np.tile(ids, 12))
        kk.append((T.T @ K @ T).ravel())
        mm.append((T.T @ M @ T).ravel())
        force[ids] += f
        elem_load.append(q)
    ij = (np.concatenate(rows), np.concatenate(cols))
    K = coo_matrix((np.concatenate(kk), ij), shape=(ndof, ndof)).tocsr()
    M = coo_matrix((np.concatenate(mm), ij), shape=(ndof, ndof)).tocsr()
    n = c.bays * c.elements_per_bay
    # Four vertical bearings; lateral guide at same girder ends, one axial pin.
    fixed = np.asarray(
        sorted([2, 6 * n + 2, 6 * (n + 1) + 2, 6 * (2 * n + 1) + 2, 1, 6 * n + 1, 0])
    )
    free = np.setdiff1d(np.arange(ndof), fixed)
    return nodes, edges, group, K, M, force, fixed, free, np.asarray(elem_load)


def solve(c=FootbridgeConfig()):
    n, e, g, K, M, F, fixed, free, loads = assemble(c)
    KF = K[free][:, free]
    MF = M[free][:, free]
    u = np.zeros(len(F))
    u[free] = spsolve(KF, F[free])
    reaction = K @ u - F
    # First eight physical modes, including lateral/torsional frame modes.
    if len(free) < 20:
        vals, vec = eigh(KF.toarray(), MF.toarray(), subset_by_index=(0, 7))
    else:
        vals, vec = eigsh(KF, k=8, M=MF, sigma=0, which="LM", v0=np.linspace(0.9, 1.1, len(free)))
    idx = np.argsort(vals)
    vals = vals[idx]
    vec = vec[:, idx]
    modes = np.zeros((len(F), len(vals)))
    modes[free] = vec
    if np.any(vals <= 0):
        raise ValueError("nonpositive modal eigenvalue")
    # Select lowest mode with primarily vertical translational modal content; phase aligned deterministically.
    mode_xyz = modes.reshape(len(n), 6, -1)
    participation = (mode_xyz[:, 2, :] ** 2).sum(axis=0) / np.maximum(
        (mode_xyz[:, :3, :] ** 2).sum(axis=(0, 1)), 1e-300
    )
    candidate = np.flatnonzero(participation > 0.6)
    if not len(candidate):
        raise ValueError("no vertical-dominant mode among first eight")
    vmode = int(candidate[0])
    for j in range(len(vals)):
        sel = np.argmax(np.abs(modes[:, j]))
        if modes[sel, j] < 0:
            modes[:, j] *= -1
    out = dict(
        nodes_m=n,
        elements=e,
        group=g,
        displacement=u.reshape(-1, 6),
        reaction=reaction.reshape(-1, 6),
        applied_load=F.reshape(-1, 6),
        element_line_load_n_m=loads,
        eigenvalue_rad2_s2=vals,
        mode_shapes=modes.reshape(len(n), 6, -1),
        vertical_mode_index=np.asarray(vmode),
    )
    audit(c, out)
    return out


def audit(c, r):
    n, e, g, K, M, F, fixed, free, loads = assemble(c)
    u = np.asarray(r["displacement"]).ravel()
    reaction = np.asarray(r["reaction"]).ravel()
    V = np.asarray(r["mode_shapes"]).reshape(len(F), -1)
    vals = np.asarray(r["eigenvalue_rad2_s2"])
    if (
        not all(
            np.array_equal(r[k], v)
            for k, v in (
                ("nodes_m", n),
                ("elements", e),
                ("group", g),
                ("element_line_load_n_m", loads),
                ("applied_load", F.reshape(-1, 6)),
            )
        )
        or u.shape != F.shape
        or reaction.shape != F.shape
        or V.shape != (len(F), 8)
        or vals.shape != (8,)
        or not all(np.isfinite(a).all() for a in (u, reaction, V, vals))
        or np.any(vals <= 0)
        or np.any(np.diff(vals) < 0)
        or np.max(np.abs(u[fixed])) > 1e-12
        or np.max(np.abs(V[fixed])) > 1e-12
        or not np.allclose(reaction, K @ u - F, rtol=1e-8, atol=1e-5)
    ):
        raise ValueError("native frame geometry, boundary, loads or reactions mismatch")
    ext = (F + reaction).reshape(-1, 6)
    force = np.sum(ext[:, :3], axis=0)
    moment = np.sum(np.cross(n, ext[:, :3]) + ext[:, 3:], axis=0)
    force_scale = np.sum(np.abs(F.reshape(-1, 6)[:, :3]))
    force_error = np.linalg.norm(force) / force_scale
    moment_error = np.linalg.norm(moment) / (force_scale * c.span_m)
    static_res = np.max(np.abs((K @ u - F)[free])) / force_scale
    work = float(F @ u)
    strain = float(u @ K @ u)
    energy_error = abs(work - strain) / max(abs(work), 1e-12)
    KV = K @ V
    MV = M @ V
    eig_res = np.linalg.norm((KV - MV * vals)[free], axis=0) / np.maximum(
        np.linalg.norm(KV[free], axis=0), 1e-12
    )
    orth = np.max(np.abs(V.T @ MV - np.eye(8)))
    mode_xyz = V.reshape(len(n), 6, -1)
    participation = (mode_xyz[:, 2, :] ** 2).sum(axis=0) / np.maximum(
        (mode_xyz[:, :3, :] ** 2).sum(axis=(0, 1)), 1e-300
    )
    vmode = np.flatnonzero(participation > 0.6)
    if (
        not len(vmode)
        or int(r["vertical_mode_index"]) != int(vmode[0])
        or max(force_error, moment_error, static_res, energy_error) > 1e-8
        or max(eig_res) > 1e-6
        or orth > 1e-7
    ):
        raise ValueError("independent static/modal balance or vertical mode mismatch")
    return {
        "force_relative": float(force_error),
        "moment_relative": float(moment_error),
        "static_residual_relative": float(static_res),
        "energy_relative": float(energy_error),
        "modal_residual_relative": float(max(eig_res)),
        "mass_orthogonality_error": float(orth),
        "max_downward_deflection_m": float(-u.reshape(-1, 6)[:, 2].min()),
        "first_frequency_hz": float(np.sqrt(vals[0]) / (2 * np.pi)),
        "first_vertical_frequency_hz": float(np.sqrt(vals[vmode[0]]) / (2 * np.pi)),
        "vertical_mode_index": int(vmode[0]),
        "vertical_participation": float(participation[vmode[0]]),
        "vertical_load_n": float(-F.reshape(-1, 6)[:, 2].sum()),
        "strain_energy_j": strain / 2,
        "nodes": len(n),
        "members": len(e),
    }


def beam_limit(n=8, L=24.0, q=3000.0):
    """Isolated uniform pinned simply supported beam, independent closed-form EB comparison."""
    sec = i_section(0.85, 0.30, 0.022, 0.012)
    E = 210e9
    rho = 7850.0
    G = E / 2.6
    K = np.zeros((2 * (n + 1), 2 * (n + 1)))
    M = np.zeros_like(K)
    F = np.zeros(len(K))
    k, m = matrices(L / n, sec, E, G, rho)
    idx = [2, 4, 8, 10]
    for j in range(n):
        dofs = np.arange(2 * j, 2 * j + 4)
        K[np.ix_(dofs, dofs)] += k[np.ix_(idx, idx)]
        M[np.ix_(dofs, dofs)] += m[np.ix_(idx, idx)]
        F[dofs] += element_load(-q, L / n)[idx]
    free = np.setdiff1d(np.arange(len(F)), [0, 2 * n])
    u = np.zeros(len(F))
    u[free] = np.linalg.solve(K[np.ix_(free, free)], F[free])
    vals = eigh(K[np.ix_(free, free)], M[np.ix_(free, free)], eigvals_only=True)
    exact_w = 5 * q * L**4 / (384 * E * sec[1])
    exact_f = np.pi / (2 * L**2) * np.sqrt(E * sec[1] / (rho * sec[0]))
    return {
        "deflection_relative_error": float(abs(-u[::2].min() - exact_w) / exact_w),
        "frequency_relative_error": float(abs(np.sqrt(vals[0]) / (2 * np.pi) - exact_f) / exact_f),
        "analytic_deflection_m": float(exact_w),
        "analytic_frequency_hz": float(exact_f),
    }
