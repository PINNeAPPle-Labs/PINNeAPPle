"""Dimensionless synthetic passive-tracer diffusion and linear removal.

Mathematical porous-sheet analogue only. No drug, dose, clinical, toxicity,
biological calibration or medical inference. FV mixed Dirichlet/no-flux,
positive diffusivity, implicit Euler and complete boundary inventory.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import factorized

LIMITATIONS = (
    "Dimensionless synthetic passive tracer sheet; no real biological tissue, substance, dose, "
    "clinical, pharmaceutical, toxicological or experimental validation. "
    "Linear mathematical removal only. Existing PDE preset unchanged."
)


@dataclass(frozen=True)
class TracerConfig:
    length: float = 1.0
    width: float = 0.65
    diffusivity: float = 0.12
    contrast: float = 0.55
    anisotropy: float = 0.65
    removal: float = 0.18
    inlet: float = 1.0
    duration: float = 1.2
    nx: int = 24
    ny: int = 16
    n_steps: int = 120
    homogeneous: bool = False

    def validate(self):
        v = [
            self.length,
            self.width,
            self.diffusivity,
            self.contrast,
            self.anisotropy,
            self.removal,
            self.inlet,
            self.duration,
        ]
        if (
            not np.all(np.isfinite(v))
            or min(
                self.length,
                self.width,
                self.diffusivity,
                self.anisotropy,
                self.inlet,
                self.duration,
            )
            <= 0
            or not 0 <= self.contrast < 0.9
            or self.removal < 0
        ):
            raise ValueError("Finite positive abstract coefficients required")
        if (
            any(not isinstance(n, int) or not 4 <= n <= 256 for n in (self.nx, self.ny))
            or self.nx * self.ny > 50000
            or not isinstance(self.n_steps, int)
            or not 4 <= self.n_steps <= 4000
            or self.n_steps % 4
        ):
            raise ValueError("Unsupported grid or temporal resolution")


def mesh(c):
    c.validate()
    h = np.array([c.length / c.nx, c.width / c.ny])
    x = (np.arange(c.nx) + 0.5) * h[0]
    y = (np.arange(c.ny) + 0.5) * h[1]
    X, Y = np.meshgrid(x, y, indexing="ij")
    shape = np.stack((X, Y), axis=-1)
    s = (
        np.ones_like(X)
        if c.homogeneous
        else 1 + c.contrast * np.sin(2 * np.pi * X / c.length) * np.cos(np.pi * Y / c.width)
    )
    D = c.diffusivity * s[..., None] * np.array([1.0, c.anisotropy])
    return shape, h, D


def conductances(c, h, D):
    G = []
    vol = np.prod(h)
    for axis in range(2):
        d = np.moveaxis(D[..., axis], axis, 0)
        g = np.zeros((d.shape[0] + 1, *d.shape[1:]))
        g[1:-1] = vol / h[axis] ** 2 * 2 * d[:-1] * d[1:] / (d[:-1] + d[1:])
        if axis == 0:
            g[0] = 2 * vol / h[0] ** 2 * d[0]
        G.append(np.moveaxis(g, 0, axis))
    return G


def flux(c, C, G):
    F = []
    for axis, g in enumerate(G):
        z = np.moveaxis(C, axis, 0)
        gg = np.moveaxis(g, axis, 0)
        f = np.zeros_like(gg)
        f[1:-1] = gg[1:-1] * (z[:-1] - z[1:])
        if axis == 0:
            f[0] = gg[0] * (c.inlet - z[0])
        F.append(np.moveaxis(f, 0, axis))
    return F


def analytic_cell_average(c, t):
    """Independent mixed-boundary Fourier solution, homogeneous D, zero start.

    Exact cell averages of the constant-inlet, right insulated solution;
    avoids a fictitious nonzero initial value at the inflow boundary.
    """
    if not c.homogeneous:
        raise ValueError("Analytic control requires homogeneous sheet")
    _, h, _ = mesh(c)
    lo = np.arange(c.nx) * h[0]
    hi = lo + h[0]
    L = c.length
    k = np.sqrt(c.removal / c.diffusivity)
    S = (
        (np.sinh(k * (L - lo)) - np.sinh(k * (L - hi))) / (k * h[0] * np.cosh(k * L)) * c.inlet
        if k > 0
        else np.full(c.nx, c.inlet)
    )
    w = (np.arange(1200) + 0.5) * np.pi / L
    B = -2 * c.inlet * w / (L * (w * w + k * k))
    basis = (np.cos(w[:, None] * lo) - np.cos(w[:, None] * hi)) / (w[:, None] * h[0])
    t = np.asarray(t)
    E = np.exp(-(c.diffusivity * w * w + c.removal)[None, :] * t[:, None])
    A = S[None, :] + (E * B) @ basis
    A[t == 0] = 0.0
    return np.repeat(A[:, :, None], c.ny, axis=2)


def solve(c):
    q, h, D = mesh(c)
    G = conductances(c, h, D)
    N = (c.nx, c.ny)
    vol = np.prod(h)
    ids = np.arange(np.prod(N)).reshape(N)
    diag = np.full(N, c.removal * vol)
    b = np.zeros(N)
    rows = []
    cols = []
    vals = []
    for axis, g in enumerate(G):
        i = np.moveaxis(ids, axis, 0)
        a = np.moveaxis(diag, axis, 0)
        gg = np.moveaxis(g, axis, 0)
        a[:-1] += gg[1:-1]
        a[1:] += gg[1:-1]
        rows.extend([i[:-1].ravel(), i[1:].ravel()])
        cols.extend([i[1:].ravel(), i[:-1].ravel()])
        vals.extend([-gg[1:-1].ravel()] * 2)
        if axis == 0:
            a[0] += gg[0]
            b[0] += gg[0] * c.inlet
    rows.append(ids.ravel())
    cols.append(ids.ravel())
    vals.append(diag.ravel())
    A = coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(ids.size, ids.size),
    ).tocsc()
    t = np.linspace(0, c.duration, c.n_steps + 1)
    dt = t[1]
    step = factorized(eye(ids.size, format="csc") * (vol / dt) + A)
    C = np.zeros((len(t), *N))
    Fx = np.zeros((c.n_steps, c.nx + 1, c.ny))
    Fy = np.zeros((c.n_steps, c.nx, c.ny + 1))
    for i in range(c.n_steps):
        C[i + 1] = step(b.ravel() + vol / dt * C[i].ravel()).reshape(N)
        Fx[i], Fy[i] = flux(c, C[i + 1], G)
    return dict(query=q, time=t, spacing=h, diffusivity=D, concentration=C, flux_x=Fx, flux_y=Fy)


def audit(c, r):
    q, h, D = mesh(c)
    vol = np.prod(h)
    G = conductances(c, h, D)
    for k, v in (
        ("query", q),
        ("spacing", h),
        ("diffusivity", D),
        ("time", np.linspace(0, c.duration, c.n_steps + 1)),
    ):
        if not np.array_equal(r[k], v):
            raise ValueError("Native geometry/material/time mismatch")
    C = r["concentration"]
    if C.shape != (c.n_steps + 1, c.nx, c.ny) or not np.all(np.isfinite(C)):
        raise ValueError("Invalid native concentration")
    dt = r["time"][1]
    F = [flux(c, z, G) for z in C[1:]]
    fx = np.array([f[0] for f in F])
    fy = np.array([f[1] for f in F])
    removed = dt * c.removal * vol * C[1:]
    incoming = dt * np.sum(fx[:, 0, :], axis=1)
    delta = vol * np.diff(C, axis=0)
    defect = delta + dt * (np.diff(fx, axis=1) + np.diff(fy, axis=2)) + removed
    denom = max(float(np.sum(abs(incoming))), 1e-30)
    M = vol * np.sum(C, axis=(1, 2))
    R = np.sum(removed, axis=(1, 2))
    ledger = M[1:] - M[0] - np.cumsum(incoming - R)
    d = {
        "local_inventory_relative": float(np.sum(abs(defect)) / denom),
        "global_inventory_relative": float(np.max(abs(ledger)) / denom),
        "flux_archive_relative": float(
            max(
                np.linalg.norm(r[k] - a) / max(np.linalg.norm(a), 1e-30)
                for k, a in (("flux_x", fx), ("flux_y", fy))
            )
        ),
        "initial_max_scaled": float(np.max(abs(C[0])) / c.inlet),
        "range_excess_scaled": float(max(0, -np.min(C), np.max(C) - c.inlet) / c.inlet),
        "impermeable_flux_relative": float(
            (np.sum(abs(fx[:, -1])) + np.sum(abs(fy[:, :, [0, -1]]))) * dt / denom
        ),
        "injected_inventory": float(np.sum(incoming)),
        "removed_inventory": float(np.sum(R)),
        "final_inventory": float(M[-1]),
        "max_concentration": float(np.max(C)),
        "mean_transverse_gradient": float(np.mean(abs(np.diff(C[-1], axis=1))) / h[1]),
    }
    if c.homogeneous:
        ref = analytic_cell_average(c, r["time"][[c.n_steps // 4, c.n_steps // 2, c.n_steps]])
        sel = C[[c.n_steps // 4, c.n_steps // 2, c.n_steps]]
        d["analytic_relative_l2"] = float(np.linalg.norm(sel - ref) / np.linalg.norm(ref))
        d["analytic_final_relative_l2"] = float(
            np.linalg.norm(sel[-1] - ref[-1]) / np.linalg.norm(ref[-1])
        )
    return d
