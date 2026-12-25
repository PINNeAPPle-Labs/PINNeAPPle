"""Steady 3-D single-phase Darcy pressure: diagonal permeability and FV checks.

Civil porous rock laboratory reference, not a field reservoir prediction.
Cell-centred TPFA is consistent for orthogonal grids and aligned diagonal K only.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

LIMITATIONS = (
    "Single-phase incompressible Darcy flow, orthogonal rock block and aligned diagonal permeability, "
    "synthetic permeability/source, impermeable lateral faces. No wells, multiphase, gravity, fracture, "
    "geochemistry or field calibration. Does not replace the existing dimensionless scalar PDE preset."
)


@dataclass(frozen=True)
class DarcyConfig:
    length_m: float = 12.0
    width_m: float = 6.0
    height_m: float = 4.0
    permeability_m2: float = 2e-13
    contrast: float = 3.0
    anisotropy_y: float = 0.55
    anisotropy_z: float = 0.23
    viscosity_pa_s: float = 0.001
    pressure_drop_pa: float = 2e5
    nx: int = 12
    ny: int = 8
    nz: int = 6
    mode: str = "heterogeneous"

    def validate(self):
        vals = [
            self.length_m,
            self.width_m,
            self.height_m,
            self.permeability_m2,
            self.contrast,
            self.anisotropy_y,
            self.anisotropy_z,
            self.viscosity_pa_s,
            self.pressure_drop_pa,
        ]
        if not np.all(np.isfinite(vals)) or min(vals) <= 0 or self.contrast < 1:
            raise ValueError("Positive finite geometry/material/pressure parameters required")
        if (
            any(not isinstance(n, int) or n < 4 or n > 100 for n in (self.nx, self.ny, self.nz))
            or self.nx * self.ny * self.nz > 250000
        ):
            raise ValueError("Unsupported resolution")
        if self.mode not in ("heterogeneous", "uniform", "layered", "manufactured") or (
            self.mode == "layered" and self.nx % 2
        ):
            raise ValueError("Unsupported permeability/source mode or nonaligned layer")


def mesh(c):
    c.validate()
    n = (c.nx, c.ny, c.nz)
    L = np.array([c.length_m, c.width_m, c.height_m])
    h = L / np.array(n)
    xyz = tuple((np.arange(i) + 0.5) * a for i, a in zip(n, h, strict=True))
    X, Y, Z = np.meshgrid(*xyz, indexing="ij")
    q = np.stack((X, Y, Z), axis=-1)
    u, v, w = np.moveaxis(q / L, -1, 0)
    a = np.array([1.0, c.anisotropy_y, c.anisotropy_z])
    if c.mode == "heterogeneous":
        # smooth 3D permeability field; bounded positive and mesh independent
        scalar = np.exp(
            np.log(c.contrast) * np.sin(2 * np.pi * u) * np.cos(np.pi * v) * np.cos(np.pi * w)
        )
    elif c.mode == "layered":
        scalar = np.where(u < 0.5, 1.0, c.contrast)
    else:
        scalar = np.ones(n)
    K = scalar[..., None] * c.permeability_m2 * a
    source = np.zeros(n)
    exact = None
    if c.mode == "manufactured":
        wave = 0.1 * c.pressure_drop_pa * np.sin(np.pi * u) * np.cos(np.pi * v) * np.cos(np.pi * w)
        exact = c.pressure_drop_pa * (1 - u) + wave
        source = (c.permeability_m2 / c.viscosity_pa_s) * sum(a * (np.pi / L) ** 2) * wave
    elif c.mode == "uniform":
        exact = c.pressure_drop_pa * (1 - u)
    elif c.mode == "layered":
        r = np.minimum(u, 0.5) + np.maximum(u - 0.5, 0) / c.contrast
        exact = c.pressure_drop_pa * (1 - r / (0.5 + 0.5 / c.contrast))
    return q, h, K, source, exact


def conductances(c, h, K):
    M = K / c.viscosity_pa_s
    vol = np.prod(h)
    G = []
    for axis in range(3):
        vl = np.moveaxis(M[..., axis], axis, 0)
        g = np.zeros((vl.shape[0] + 1, *vl.shape[1:]))
        g[1:-1] = (vol / h[axis] ** 2) * 2 * vl[:-1] * vl[1:] / (vl[:-1] + vl[1:])
        if axis == 0:
            g[0] = 2 * vol / h[axis] ** 2 * vl[0]
            g[-1] = 2 * vol / h[axis] ** 2 * vl[-1]
        G.append(np.moveaxis(g, 0, axis))
    return G


def fluxes(c, p, G):
    result = []
    for axis, g in enumerate(G):
        v = np.moveaxis(p, axis, 0)
        gg = np.moveaxis(g, axis, 0)
        f = np.zeros_like(gg)
        f[1:-1] = gg[1:-1] * (v[:-1] - v[1:])
        if axis == 0:
            f[0] = gg[0] * (c.pressure_drop_pa - v[0])
            f[-1] = gg[-1] * v[-1]
        result.append(np.moveaxis(f, 0, axis))
    return result


def solve(c):
    q, h, K, s, exact = mesh(c)
    G = conductances(c, h, K)
    n = s.shape
    ids = np.arange(s.size).reshape(n)
    diag = np.zeros(n)
    b = s * np.prod(h)
    rows = []
    cols = []
    vals = []
    for axis, g in enumerate(G):
        i = np.moveaxis(ids, axis, 0)
        d = np.moveaxis(diag, axis, 0)
        gg = np.moveaxis(g, axis, 0)
        d[:-1] += gg[1:-1]
        d[1:] += gg[1:-1]
        rows.extend([i[:-1].ravel(), i[1:].ravel()])
        cols.extend([i[1:].ravel(), i[:-1].ravel()])
        vals.extend([-gg[1:-1].ravel()] * 2)
        if axis == 0:
            d[0] += gg[0]
            d[-1] += gg[-1]
            b[0] += gg[0] * c.pressure_drop_pa
    rows.append(ids.ravel())
    cols.append(ids.ravel())
    vals.append(diag.ravel())
    A = coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(s.size, s.size)
    ).tocsr()
    p = spsolve(A, b.ravel()).reshape(n)
    F = fluxes(c, p, G)
    return {
        "centers_m": q,
        "spacing_m": h,
        "permeability_m2": K,
        "source_s_inv": s,
        "pressure_pa": p,
        "flux_x_m3_s": F[0],
        "flux_y_m3_s": F[1],
        "flux_z_m3_s": F[2],
    }


def ledger(c, p):
    q, h, K, s, exact = mesh(c)
    if p.shape != s.shape or not np.all(np.isfinite(p)):
        raise ValueError("Finite pressure grid required")
    G = conductances(c, h, K)
    F = fluxes(c, p, G)
    div = sum(np.diff(f, axis=i) for i, f in enumerate(F))
    sv = s * np.prod(h)
    net = float(np.sum(F[0][-1]) - np.sum(F[0][0]))
    norm = max(float(np.sum(abs(F[0][0])) + np.sum(abs(F[0][-1])) + np.sum(abs(sv))), 1e-30)
    diss = sum(
        float(np.sum(np.divide(f * f, g, out=np.zeros_like(f), where=g > 0)))
        for f, g in zip(F, G, strict=True)
    )
    work = float(c.pressure_drop_pa * np.sum(F[0][0]) + np.sum(p * sv))
    # independent pressure work and flux dissipation, physical W
    transverse = [
        0.5
        * (
            np.take(F[i], range(p.shape[i]), axis=i)
            + np.take(F[i], range(1, p.shape[i] + 1), axis=i)
        )
        / (np.prod(h) / h[i])
        for i in (1, 2)
    ]
    d = {
        "local_mass_relative": float(np.sum(abs(div - sv)) / norm),
        "global_mass_relative": abs(net - float(np.sum(sv))) / norm,
        "pressure_work_relative": abs(work - diss) / max(abs(work), abs(diss), 1e-30),
        "lateral_flux_relative": float(
            sum(np.sum(abs(np.take(F[i], [0, -1], axis=i))) for i in (1, 2)) / norm
        ),
        "pressure_range_excess_scaled": float(
            max(0, -np.min(p), np.max(p) - c.pressure_drop_pa) / c.pressure_drop_pa
        ),
        "inflow_m3_s": float(np.sum(F[0][0])),
        "outflow_m3_s": float(np.sum(F[0][-1])),
        "dissipation_w": diss,
        "mean_transverse_velocity_m_s": float(np.mean(np.hypot(*transverse))),
        "transverse_flux_l1_m3_s": float(sum(np.sum(abs(f)) for f in F[1:])),
    }
    if exact is not None:
        d["analytic_pressure_relative_l2"] = float(
            np.linalg.norm(p - exact) / np.linalg.norm(exact)
        )
    if c.mode in ("uniform", "layered"):
        resistance = c.length_m / (c.permeability_m2 / c.viscosity_pa_s)
        if c.mode == "layered":
            resistance *= 0.5 + 0.5 / c.contrast
        Q = c.pressure_drop_pa * c.width_m * c.height_m / resistance
        d["analytic_flow_relative"] = abs(d["inflow_m3_s"] - Q) / Q
    return d


def audit(c, r):
    q, h, K, s, _ = mesh(c)
    for key, expected in (
        ("centers_m", q),
        ("spacing_m", h),
        ("permeability_m2", K),
        ("source_s_inv", s),
    ):
        if not np.array_equal(r[key], expected):
            raise ValueError("Native mesh/material/source archive mismatch")
    p = r["pressure_pa"]
    G = conductances(c, h, K)
    F = fluxes(c, p, G)
    d = ledger(c, p)
    d["flux_archive_relative"] = float(
        max(
            np.linalg.norm(r[k] - f) / max(np.linalg.norm(f), 1e-30)
            for k, f in zip(("flux_x_m3_s", "flux_y_m3_s", "flux_z_m3_s"), F, strict=True)
        )
    )
    return d
