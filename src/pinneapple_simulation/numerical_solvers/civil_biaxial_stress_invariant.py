"""Civil plane-stress biaxial material coupon; linear elasticity and stress invariant only."""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.sparse.linalg import spsolve

from .civil_plane_strain_hole import mesh as hole_mesh
from .civil_plane_strain_hole import moment, q4_operators
from .civil_plane_stress_tapered_coupon import full_constitutive, material


@dataclass(frozen=True)
class BiaxialConfig:
    width_m: float = 0.70
    height_m: float = 0.45
    radius_m: float = 0.075
    thickness: float = 0.003
    E: float = 70e9
    nu: float = 0.28
    sx: float = 1.0e6
    sy: float = 0.6e6
    tau: float = 0.2e6
    n: int = 8

    def __post_init__(self):
        if not np.isfinite(list(asdict(self).values())).all() or not (
            0.5 <= self.width_m <= 1.0
            and 0.35 <= self.height_m <= 0.65
            and 0 <= self.radius_m <= 0.12
            and self.radius_m < 0.3 * min(self.width_m, self.height_m)
            and 0.001 <= self.thickness <= 0.005
            and 20e9 <= self.E <= 150e9
            and 0.15 <= self.nu <= 0.4
            and 0 <= self.sx <= 2e6
            and 0 <= self.sy <= 2e6
            and abs(self.tau) <= 0.5e6
            and isinstance(self.n, int)
            and 4 <= self.n <= 40
        ):
            raise ValueError("Outside ordinary civil static plane-stress coupon parameters")


def mesh(c):
    if c.radius_m:
        return hole_mesh(c)
    x = np.linspace(-c.width_m / 2, c.width_m / 2, c.n + 1)
    y = np.linspace(-c.height_m / 2, c.height_m / 2, c.n + 1)
    p = np.stack(np.meshgrid(x, y, indexing="ij"), axis=-1).reshape(-1, 2)
    ids = np.arange(len(p)).reshape(c.n + 1, c.n + 1)
    cells = np.column_stack(
        (ids[:-1, :-1].ravel(), ids[1:, :-1].ravel(), ids[1:, 1:].ravel(), ids[:-1, 1:].ravel())
    )
    bottom = np.column_stack((ids[:-1, 0], ids[1:, 0]))
    right = np.column_stack((ids[-1, :-1], ids[-1, 1:]))
    top = np.column_stack((ids[1:, -1][::-1], ids[:-1, -1][::-1]))
    left = np.column_stack((ids[0, 1:][::-1], ids[0, :-1][::-1]))
    return p, cells, np.vstack((bottom, right, top, left)), np.zeros(4 * c.n, int)


def assemble(c):
    p, cells, edges, tags = mesh(c)
    D = material(c)
    K, dofs, B, det = q4_operators(p, cells, D, c.thickness)
    tensor = np.array([[c.sx, c.tau], [c.tau, c.sy]])
    f = np.zeros((len(p), 2))
    for e in edges[tags != 3]:
        d = p[e[1]] - p[e[0]]
        normal_length = np.array([d[1], -d[0]])
        f[e] += c.thickness * (tensor @ normal_length) / 2
    a = np.argmin(np.linalg.norm(p - [-c.width_m / 2, -c.height_m / 2], axis=1))
    b = np.argmin(np.linalg.norm(p - [c.width_m / 2, -c.height_m / 2], axis=1))
    fixed = np.array([2 * a, 2 * a + 1, 2 * b + 1])
    return p, cells, edges, tags, K, dofs, B, det, D, f, fixed


def vm(s):
    return np.sqrt(
        np.maximum(s[..., 0] ** 2 - s[..., 0] * s[..., 1] + s[..., 1] ** 2 + 3 * s[..., 2] ** 2, 0)
    )


def recover(c, o, u):
    p, cells, edges, tags, K, dofs, B, det, D, f, fixed = o
    strain = np.einsum("egij,ej->egi", B, u.ravel()[dofs])
    s = strain @ D.T
    accum = np.zeros((len(p), 3))
    w = np.zeros(len(p))
    integ = np.sum(s * det[:, :, None], axis=1)
    np.add.at(accum, cells, np.broadcast_to(integ[:, None, :], (len(cells), 4, 3)))
    np.add.at(w, cells, np.broadcast_to(det.sum(axis=1)[:, None], cells.shape))
    sn = accum / w[:, None]
    return strain, s, sn, vm(s), vm(sn)


def solve(c):
    o = assemble(c)
    p, cells, edges, tags, K, dofs, B, det, D, f, fixed = o
    u = np.zeros(2 * len(p))
    free = np.setdiff1d(np.arange(len(u)), fixed)
    u[free] = spsolve(K[free][:, free], f.ravel()[free])
    u = u.reshape(-1, 2)
    e, s, sn, gvm, nvm = recover(c, o, u)
    return dict(
        points=p,
        cells=cells,
        boundary_edges=edges,
        boundary_tags=tags,
        displacement=u,
        strain=e,
        stress=s,
        nodal_stress=sn,
        gauss_vm=gvm,
        nodal_vm=nvm,
        applied_force=f,
        reaction=(K @ u.ravel() - f.ravel()).reshape(-1, 2),
        fixed_dofs=fixed,
        gauss_det=det,
    )


def invariant_eigen(s):
    t = np.zeros((*s.shape[:-1], 3, 3))
    t[..., 0, 0] = s[..., 0]
    t[..., 1, 1] = s[..., 1]
    t[..., 0, 1] = t[..., 1, 0] = s[..., 2]
    p = np.linalg.eigvalsh(t)
    d = p - p.mean(axis=-1, keepdims=True)
    return np.sqrt(1.5 * np.sum(d * d, axis=-1))


def diagnostics(c, u, learned_vm=None):
    o = assemble(c)
    p, cells, edges, tags, K, dofs, B, det, D, f, fixed = o
    u = np.asarray(u)
    if u.shape != (len(p), 2) or not np.isfinite(u).all():
        raise ValueError("Complete finite displacement required")
    e, s, sn, gvm, nvm = recover(c, o, u)
    r = K @ u.ravel() - f.ravel()
    free = np.setdiff1d(np.arange(len(r)), fixed)
    react = np.zeros(len(r))
    react[fixed] = r[fixed]
    force_scale = max(
        np.linalg.norm(f),
        max(c.sx, c.sy, abs(c.tau)) * c.thickness * max(c.width_m, c.height_m),
        1.0,
    )
    stress_scale = max(c.sx, c.sy, abs(c.tau), 1.0)
    disp_scale = max(stress_scale * max(c.width_m, c.height_m) / c.E, 1e-10)
    energy = 0.5 * np.sum(np.sum(e * s, axis=2) * det) * c.thickness
    work = 0.5 * np.sum(u * f)
    full, ez = full_constitutive(c, e)
    total = f + react.reshape(-1, 2)
    hole = p[edges[tags == 3, 0]]
    # True polygon hole area (not analytic circle): shoelace.
    area = c.width_m * c.height_m
    if len(hole):
        area -= (
            abs(np.sum(hole[:, 0] * np.roll(hole[:, 1], -1) - hole[:, 1] * np.roll(hole[:, 0], -1)))
            / 2
        )
    d = dict(
        free_relative=float(np.linalg.norm(r[free]) / force_scale),
        force_relative=float(np.linalg.norm(total.sum(axis=0)) / force_scale),
        moment_relative=float(abs(moment(p, total)) / (force_scale * max(c.width_m, c.height_m))),
        applied_force_relative=float(np.linalg.norm(f.sum(axis=0)) / force_scale),
        applied_moment_relative=float(
            abs(moment(p, f)) / (force_scale * max(c.width_m, c.height_m))
        ),
        fixed_relative=float(np.max(abs(u.ravel()[fixed])) / disp_scale),
        support_reaction_relative=float(np.linalg.norm(react) / force_scale),
        energy_relative=float(abs(energy - work) / max(abs(energy), abs(work), 1e-15)),
        area_relative=float(abs(det.sum() - area) / area),
        constitutive_relative=float(np.max(abs(full[:, :, [0, 1, 3]] - s)) / stress_scale),
        sigma_zz_relative=float(np.max(abs(full[:, :, 2])) / stress_scale),
        invariant_relative=float(
            max(np.max(abs(gvm - invariant_eigen(s))), np.max(abs(nvm - invariant_eigen(sn))))
            / stress_scale
        ),
        elastic_energy_j=float(energy),
        peak_gauss_vm_pa=float(gvm.max()),
        mean_gauss_vm_pa=float(np.sum(gvm * det) / det.sum()),
        max_displacement_m=float(np.max(np.linalg.norm(u, axis=1))),
    )
    if learned_vm is not None:
        learned_vm = np.asarray(learned_vm)
        if learned_vm.shape != nvm.shape or not np.isfinite(learned_vm).all():
            raise ValueError("Complete learned invariant required")
        d["learned_vm_relative"] = float(
            np.linalg.norm(learned_vm - nvm) / (stress_scale * np.sqrt(len(nvm)))
        )
        d["negative_vm_relative"] = float(max(0.0, -learned_vm.min()) / stress_scale)
    return d


def audit(c, r):
    fresh = solve(c)
    for k, v in fresh.items():
        if (
            k not in r
            or np.shape(r[k]) != np.shape(v)
            or not np.allclose(r[k], v, rtol=1e-9, atol=1e-10)
        ):
            raise ValueError(f"Archived {k} mismatch")
    d = diagnostics(c, r["displacement"], r["nodal_vm"])
    if c.radius_m == 0:
        p = r["points"] + np.array([c.width_m / 2, c.height_m / 2])
        ex = (c.sx - c.nu * c.sy) / c.E
        ey = (c.sy - c.nu * c.sx) / c.E
        gamma = 2 * (1 + c.nu) * c.tau / c.E
        exact = np.column_stack((ex * p[:, 0] + gamma * p[:, 1], ey * p[:, 1]))
        stress = np.array([c.sx, c.sy, c.tau])
        scale = max(c.sx, c.sy, abs(c.tau), 1.0)
        d["uniform_displacement_relative"] = float(
            np.linalg.norm(r["displacement"] - exact) / max(np.linalg.norm(exact), 1e-10)
        )
        d["uniform_stress_relative"] = float(np.max(abs(r["stress"] - stress)) / scale)
        d["uniform_invariant_relative"] = float(
            np.max(abs(r["gauss_vm"] - invariant_eigen(stress))) / scale
        )
    return d
