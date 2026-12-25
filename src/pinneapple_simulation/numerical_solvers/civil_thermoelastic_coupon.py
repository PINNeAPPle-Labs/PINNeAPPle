"""One-way steady conduction to static plane-stress thermoelasticity, civil thin coupon."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from .civil_plane_strain_hole import moment, q4_operators
from .civil_plane_stress_tapered_coupon import ThinCouponConfig, material, mesh


@dataclass(frozen=True)
class ThermoCouponConfig:
    length: float = 0.35
    grip_width: float = 0.10
    gauge_ratio: float = 0.72
    thickness: float = 0.002
    E: float = 70e9
    nu: float = 0.28
    alpha: float = 20e-6
    conductivity: float = 80.0
    hot_rise: float = 40.0
    cold_rise: float = 0.0
    support: str = "clamped"
    n: int = 8

    def __post_init__(self):
        ThinCouponConfig(
            self.length,
            self.grip_width,
            self.gauge_ratio,
            self.thickness,
            self.E,
            self.nu,
            0,
            self.n,
        )
        if not (
            0 <= self.cold_rise <= self.hot_rise <= 80
            and 0 <= self.alpha <= 30e-6
            and 10 <= self.conductivity <= 200
            and self.support in ("clamped", "free", "fixed")
        ):
            raise ValueError("Outside civil small-strain thermal coupon range")


def operators(c):
    p, cells, edges, tags = mesh(c)
    D = material(c)
    K, dofs, B, det = q4_operators(p, cells, D, c.thickness)
    G = np.stack((B[:, :, 0, 0::2], B[:, :, 1, 1::2]), axis=2)
    signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    N = np.array(
        [
            (1 + signs[:, 0] * xi) * (1 + signs[:, 1] * eta) / 4
            for xi in (-1 / np.sqrt(3), 1 / np.sqrt(3))
            for eta in (-1 / np.sqrt(3), 1 / np.sqrt(3))
        ]
    )
    kh = np.einsum("egia,egib,eg->eab", G, G, det * c.thickness * c.conductivity)
    H = coo_matrix(
        (kh.ravel(), (np.repeat(cells, 4, axis=1).ravel(), np.tile(cells, (1, 4)).ravel())),
        shape=(len(p), len(p)),
    ).tocsr()
    bottom = np.unique(edges[tags == 1])
    top = np.unique(edges[tags == 2])
    tf = np.r_[bottom, top]
    tv = np.r_[np.full(len(bottom), c.cold_rise), np.full(len(top), c.hot_rise)]
    if c.support == "clamped":
        fixed = (2 * bottom[:, None] + np.arange(2)).ravel()
    elif c.support == "fixed":
        fixed = np.arange(2 * len(p))
    else:
        # Fix one point and the horizontal component of the vertically aligned point,
        # eliminating the three rigid modes without imposing strain.
        a = bottom[np.argmin(abs(p[bottom, 0]))]
        b = top[np.argmin(abs(p[top, 0]))]
        fixed = np.array([2 * a, 2 * a + 1, 2 * b])
    return p, cells, edges, tags, K, H, dofs, B, det, G, N, D, tf, tv, fixed


def loads(c, o, T):
    p, cells, edges, tags, K, H, dofs, B, det, G, N, D, tf, tv, fixed = o
    tg = np.einsum("gi,ei->eg", N, T[cells])
    th = c.alpha * tg[:, :, None] * np.array([1, 1, 0])
    fe = np.einsum("egia,ij,egj,eg->ea", B, D, th, det * c.thickness)
    f = np.zeros(2 * len(p))
    np.add.at(f, dofs.ravel(), fe.ravel())
    return th, f


def solve(c):
    o = operators(c)
    p, cells, edges, tags, K, H, dofs, B, det, G, N, D, tf, tv, fixed = o
    T = np.zeros(len(p))
    T[tf] = tv
    free = np.setdiff1d(np.arange(len(p)), tf)
    T[free] = spsolve(H[free][:, free], -H[free][:, tf] @ tv)
    th, f = loads(c, o, T)
    u = np.zeros(len(f))
    free_u = np.setdiff1d(np.arange(len(f)), fixed)
    if len(free_u):
        u[free_u] = spsolve(K[free_u][:, free_u], f[free_u])
    strain = np.einsum("egij,ej->egi", B, u[dofs])
    elastic = strain - th
    stress = elastic @ D.T
    ez = th[:, :, 0] - c.nu / c.E * (stress[:, :, 0] + stress[:, :, 1])
    flux = -c.conductivity * np.einsum("egij,ej->egi", G, T[cells])
    return dict(
        points=p,
        cells=cells,
        boundary_edges=edges,
        boundary_tags=tags,
        temperature_rise=T,
        displacement=u.reshape(-1, 2),
        strain=strain,
        thermal_strain=th,
        stress=stress,
        epsilon_zz=ez,
        heat_flux=flux,
        heat_reaction=H @ T,
        reaction=(K @ u - f).reshape(-1, 2),
        thermal_force=f.reshape(-1, 2),
        fixed_dofs=fixed,
        thermal_fixed=tf,
        gauss_det=det,
    )


def diagnostics(c, T, u):
    o = operators(c)
    p, cells, edges, tags, K, H, dofs, B, det, G, N, D, tf, tv, fixed = o
    T = np.asarray(T)
    u = np.asarray(u)
    if (
        T.shape != (len(p),)
        or u.shape != (len(p), 2)
        or not np.isfinite(T).all()
        or not np.isfinite(u).all()
    ):
        raise ValueError("Complete finite field required")
    th, f = loads(c, o, T)
    flat = u.ravel()
    strain = np.einsum("egij,ej->egi", B, flat[dofs])
    el = strain - th
    stress = el @ D.T
    hr = H @ T
    mr = K @ flat - f
    free = np.setdiff1d(np.arange(len(p)), tf)
    fu = np.setdiff1d(np.arange(len(f)), fixed)
    heat_scale = max(
        np.linalg.norm(hr[tf]),
        c.conductivity * c.thickness * c.grip_width * max(c.hot_rise, 1.0) / c.length,
        1e-9,
    )
    force_scale = max(
        np.linalg.norm(f), c.E * c.alpha * c.hot_rise * c.thickness * c.grip_width, 1e-6
    )
    heat_energy = float(
        np.sum(np.linalg.norm(np.einsum("egij,ej->egi", G, T[cells]), axis=2) ** 2 * det)
        * c.conductivity
        * c.thickness
    )
    strain_energy = float(0.5 * np.sum(np.sum(el * stress, axis=2) * det) * c.thickness)
    # Stationarity of total potential for homogeneous essential supports: integral sigma:eps =0.
    virtual = float(np.sum(np.sum(strain * stress, axis=2) * det) * c.thickness)
    energy_scale = max(
        float(0.5 * np.sum(np.sum(th * (th @ D.T), axis=2) * det) * c.thickness), 1e-10
    )
    supports = np.zeros_like(mr)
    supports[fixed] = mr[fixed]
    thermal_scale = max(c.hot_rise, 1.0)
    disp_scale = max(c.alpha * c.hot_rise * c.length, 1e-9)
    return dict(
        heat_free_relative=float(np.linalg.norm(hr[free]) / heat_scale),
        heat_balance_relative=float(abs(hr[tf].sum()) / heat_scale),
        thermal_boundary_relative=float(np.max(abs(T[tf] - tv)) / thermal_scale),
        temperature_bound_relative=float(
            max(0.0, c.cold_rise - T.min(), T.max() - c.hot_rise) / thermal_scale
        ),
        heat_energy_relative=float(
            abs(heat_energy - T @ hr) / max(heat_energy, heat_scale * max(c.hot_rise, 1.0), 1e-9)
        ),
        mechanical_free_relative=float(np.linalg.norm(mr[fu]) / force_scale),
        fixed_relative=float(np.max(abs(flat[fixed])) / disp_scale),
        force_relative=float(np.linalg.norm(supports.reshape(-1, 2).sum(axis=0)) / force_scale),
        moment_relative=float(abs(moment(p, supports.reshape(-1, 2))) / (force_scale * c.length)),
        mechanical_energy_relative=float(abs(virtual) / energy_scale),
        heat_hot_w=float(hr[tf[len(tf) // 2 :]].sum()),
        heat_free_absolute_w=float(np.linalg.norm(hr[free])),
        heat_balance_absolute_w=float(abs(hr[tf].sum())),
        heat_energy_absolute_w_k=float(abs(heat_energy - T @ hr)),
        strain_energy_j=strain_energy,
        max_displacement_m=float(np.max(np.linalg.norm(u, axis=1))),
        mean_top_uy_m=float(u[tf[len(tf) // 2 :], 1].mean()),
        mean_temperature_rise_k=float(
            np.sum(np.einsum("gi,ei->eg", N, T[cells]) * det) / det.sum()
        ),
        peak_stress_pa=float(np.max(abs(stress))),
    )


def audit(c, r):
    fresh = solve(c)
    for k, v in fresh.items():
        if (
            k not in r
            or np.shape(r[k]) != np.shape(v)
            or not np.allclose(r[k], v, rtol=1e-9, atol=1e-10)
        ):
            raise ValueError(f"Archived {k} mismatch")
    d = diagnostics(c, r["temperature_rise"], r["displacement"])
    # Independent full 3D isotropic stress from reconstructed thickness strain.
    el = r["strain"] - r["thermal_strain"]
    ez = r["epsilon_zz"] - r["thermal_strain"][:, :, 0]
    lam = c.E * c.nu / ((1 + c.nu) * (1 - 2 * c.nu))
    mu = c.E / (2 * (1 + c.nu))
    tr = el[:, :, 0] + el[:, :, 1] + ez
    sig = np.stack(
        (2 * mu * el[:, :, 0] + lam * tr, 2 * mu * el[:, :, 1] + lam * tr, mu * el[:, :, 2]), axis=2
    )
    scale = max(c.E * c.alpha * c.hot_rise, 1.0)
    d["constitutive_relative"] = float(np.max(abs(sig - r["stress"])) / scale)
    d["sigma_zz_relative"] = float(np.max(abs(2 * mu * ez + lam * tr)) / scale)
    if c.gauge_ratio == 1:
        p = r["points"]
        T = c.cold_rise + (c.hot_rise - c.cold_rise) * p[:, 1] / c.length
        d["linear_heat_relative"] = float(
            np.linalg.norm(T - r["temperature_rise"]) / max(np.linalg.norm(T), 1e-9)
        )
        q = c.conductivity * c.thickness * c.grip_width * (c.hot_rise - c.cold_rise) / c.length
        d["heat_exact_relative"] = abs(d["heat_hot_w"] - q) / max(
            abs(q),
            c.conductivity * c.thickness * c.grip_width * max(c.hot_rise, 1.0) / c.length,
            1e-8,
        )
    if c.hot_rise == c.cold_rise and c.support == "free":
        p = r["points"]
        anchor = p[r["fixed_dofs"][0] // 2]
        expected = c.alpha * c.hot_rise * (p - anchor)
        d["free_exact_relative"] = float(
            np.linalg.norm(r["displacement"] - expected) / max(np.linalg.norm(expected), 1e-9)
        )
        d["free_stress_relative"] = d["peak_stress_pa"] / max(c.E * c.alpha * c.hot_rise, 1.0)
    if c.hot_rise == c.cold_rise and c.support == "fixed":
        expected = -c.E * c.alpha * c.hot_rise / (1 - c.nu)
        d["fixed_exact_relative"] = float(
            np.max(abs(r["stress"][:, :, :2] - expected)) / max(abs(expected), 1.0)
        )
    return d
