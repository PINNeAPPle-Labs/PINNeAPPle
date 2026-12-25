"""Steady 2-D civil refractory lining with staggered masonry seams.

Temperature-independent isotropic conduction; unit out-of-plane depth; no
wear, chemistry, radiation, plant qualification or actual furnace operation.
"""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


@dataclass(frozen=True)
class LiningConfig:
    width_m: float = 1.0
    thickness_m: float = 0.5
    seam_fraction: float = 0.05
    seam_ratio: float = 5.0
    T_hot: float = 1400.0
    T_cold: float = 350.0
    conductivity_scale: float = 1.0
    n: int = 4

    def __post_init__(self):
        v = np.array(list(asdict(self).values()), float)
        if (
            not np.isfinite(v).all()
            or self.width_m <= 0
            or self.thickness_m <= 0
            or not 0.005 <= self.seam_fraction <= 0.15
            or not 0.1 <= self.seam_ratio <= 20
            or not 0 < self.T_cold < self.T_hot
            or self.conductivity_scale <= 0
            or not isinstance(self.n, int)
            or self.n < 2
        ):
            raise ValueError("Invalid lining geometry, conductivity or temperatures")


def mesh(c):
    # Exact seam boundaries: center working layer x/W=.30 and .70,
    # insulation seam x/W=.50; middle layer remains homogeneous.
    a = c.seam_fraction / 2
    x_parts = (
        np.array([0, 0.30 - a, 0.30 + a, 0.50 - a, 0.50 + a, 0.70 - a, 0.70 + a, 1]) * c.width_m
    )
    z_parts = np.array([0, 0.2, 0.6, 1]) * c.thickness_m
    x = np.concatenate(
        [
            np.linspace(left, right, c.n, endpoint=False)
            for left, right in zip(x_parts[:-1], x_parts[1:], strict=True)
        ]
        + [x_parts[-1:]]
    )
    z = np.concatenate(
        [
            np.linspace(left, right, 2 * c.n, endpoint=False)
            for left, right in zip(z_parts[:-1], z_parts[1:], strict=True)
        ]
        + [z_parts[-1:]]
    )
    xc = (x[:-1] + x[1:]) / 2
    zc = (z[:-1] + z[1:]) / 2
    k = np.broadcast_to(
        np.repeat([1.8, 0.5, 0.08], 2 * c.n)[None, :] * c.conductivity_scale, (len(xc), len(zc))
    ).copy()
    k[abs(xc / c.width_m - 0.30) < a, : 2 * c.n] *= c.seam_ratio
    k[abs(xc / c.width_m - 0.70) < a, : 2 * c.n] *= c.seam_ratio
    k[abs(xc / c.width_m - 0.50) < a, 4 * c.n :] *= c.seam_ratio
    return x, z, k


def conductances(x, z, k):
    dx = np.diff(x)
    dz = np.diff(z)
    gx = dz[None, :] / (0.5 * dx[:-1, None] / k[:-1, :] + 0.5 * dx[1:, None] / k[1:, :])
    gz = dx[:, None] / (0.5 * dz[None, :-1] / k[:, :-1] + 0.5 * dz[None, 1:] / k[:, 1:])
    gh = 2 * k[:, 0] * dx / dz[0]
    gc = 2 * k[:, -1] * dx / dz[-1]
    return gx, gz, gh, gc


def fluxes(c, x, z, k, t):
    gx, gz, gh, gc = conductances(x, z, k)
    qx = np.zeros((len(x), len(z) - 1))
    qz = np.zeros((len(x) - 1, len(z)))
    qx[1:-1] = gx * (t[:-1] - t[1:])
    qz[:, 1:-1] = gz * (t[:, :-1] - t[:, 1:])
    qz[:, 0] = gh * (c.T_hot - t[:, 0])
    qz[:, -1] = gc * (t[:, -1] - c.T_cold)
    return qx, qz


def solve(c):
    x, z, k = mesh(c)
    gx, gz, gh, gc = conductances(x, z, k)
    ids = np.arange(k.size).reshape(k.shape)
    i = np.concatenate([ids[:-1, :].ravel(), ids[:, :-1].ravel()])
    j = np.concatenate([ids[1:, :].ravel(), ids[:, 1:].ravel()])
    g = np.concatenate([gx.ravel(), gz.ravel()])
    b = np.zeros(k.size)
    d = np.zeros(k.size)
    np.add.at(d, ids[:, 0], gh)
    np.add.at(d, ids[:, -1], gc)
    b[ids[:, 0]] = gh * c.T_hot
    b[ids[:, -1]] = gc * c.T_cold
    mat = coo_matrix(
        (np.r_[g, g, -g, -g, d], (np.r_[i, j, i, j, ids.ravel()], np.r_[i, j, j, i, ids.ravel()])),
        shape=(k.size, k.size),
    ).tocsr()
    t = spsolve(mat, b).reshape(k.shape)
    qx, qz = fluxes(c, x, z, k, t)
    return dict(x_edges=x, z_edges=z, conductivity_w_m_k=k, temperature_k=t, qx_w=qx, qz_w=qz)


def diagnostics(c, t):
    x, z, k = mesh(c)
    if t.shape != k.shape or not np.isfinite(t).all():
        raise ValueError("Invalid temperature mesh")
    qx, qz = fluxes(c, x, z, k, t)
    gx, gz, gh, gc = conductances(x, z, k)
    heat_in = float(qz[:, 0].sum())
    heat_out = float(qz[:, -1].sum())
    ref = (
        c.width_m
        * (c.T_hot - c.T_cold)
        / (c.thickness_m * (0.2 / 1.8 + 0.4 / 0.5 + 0.4 / 0.08) / c.conductivity_scale)
    )
    scale = max(ref, abs(heat_in), abs(heat_out))
    local = np.diff(qx, axis=0) + np.diff(qz, axis=1)
    diss = float(
        np.sum(qx[1:-1] ** 2 / gx)
        + np.sum(qz[:, 1:-1] ** 2 / gz)
        + np.sum(qz[:, 0] ** 2 / gh)
        + np.sum(qz[:, -1] ** 2 / gc)
    )
    work = c.T_hot * heat_in - c.T_cold * heat_out
    zc = (z[:-1] + z[1:]) / 2 / c.thickness_m
    resistance = (
        (
            np.minimum(zc, 0.2) / 1.8
            + np.clip(zc - 0.2, 0, 0.4) / 0.5
            + np.clip(zc - 0.6, 0, 0.4) / 0.08
        )
        * c.thickness_m
        / c.conductivity_scale
    )
    exact = c.T_hot - ref / c.width_m * resistance
    area = np.diff(x)[:, None] * np.diff(z)[None, :]
    return dict(
        heat_in_w=heat_in,
        heat_out_w=heat_out,
        layered_reference_heat_w=ref,
        heat_ratio=heat_out / ref,
        local_flux_relative=float(np.sum(abs(local)) / scale),
        global_flux_relative=abs(heat_in - heat_out) / scale,
        energy_identity_relative=abs(diss - work) / (scale * (c.T_hot - c.T_cold)),
        bounds_error=float(max(0, c.T_cold - t.min(), t.max() - c.T_hot)) / (c.T_hot - c.T_cold),
        layered_temperature_error=float(
            np.sqrt(np.sum(area * (t - exact) ** 2) / np.sum(area)) / (c.T_hot - c.T_cold)
        ),
        cold_face_peak_flux_w_m2=float(np.max(qz[:, -1] / np.diff(x))),
        transverse_heat_w=float(np.sum(abs(qx[1:-1])) / max(1, len(x) - 2)),
    )


def audit(c, r):
    x, z, k = mesh(c)
    for key, expected in (("x_edges", x), ("z_edges", z), ("conductivity_w_m_k", k)):
        if not np.array_equal(r[key], expected):
            raise ValueError("Native material geometry mismatch")
    t = r["temperature_k"]
    qx, qz = fluxes(c, x, z, k, t)
    for key, expected in (("qx_w", qx), ("qz_w", qz)):
        if not np.array_equal(r[key], expected):
            raise ValueError("Native face flux mismatch")
    return diagnostics(c, t)
