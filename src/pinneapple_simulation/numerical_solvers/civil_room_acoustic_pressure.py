"""Civil low-amplitude audible room scalar Helmholtz pressure reference.

Steady harmonic RMS pressure (no audio rendering), rectangular classroom
or studio, smooth illustrative mathematical source, positive bulk/wall
loss. No sonar, detection, shock, defense, targeting or optimization.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

LIMITATIONS = (
    "Low-amplitude audible civilian rectangular room scalar harmonic pressure. RMS phasor exp(+iwt), "
    "synthetic smooth source, illustrative passive wall admittance and bulk damping, no actual acoustic "
    "materials, real loudspeaker, reverberation-time prediction, sonar, detection or defense. "
    "Legacy homogeneous Dirichlet Helmholtz preset unchanged and not validated by this distinct case."
)


@dataclass(frozen=True)
class RoomAcousticConfig:
    length_m: float = 4.8
    width_m: float = 3.6
    height_m: float = 2.7
    frequency_hz: float = 80.0
    sound_speed_m_s: float = 343.0
    density_kg_m3: float = 1.2
    wall_admittance: float = 0.05
    bulk_loss: float = 0.15
    source_pa_m2: float = 0.006
    nx: int = 18
    ny: int = 14
    nz: int = 10
    manufactured: bool = False

    def validate(self):
        v = [
            self.length_m,
            self.width_m,
            self.height_m,
            self.frequency_hz,
            self.sound_speed_m_s,
            self.density_kg_m3,
            self.wall_admittance,
            self.bulk_loss,
            self.source_pa_m2,
        ]
        if (
            not np.all(np.isfinite(v))
            or not 3 <= self.length_m <= 7
            or not 2.5 <= self.width_m <= 6
            or not 2 <= self.height_m <= 4
            or not 40 <= self.frequency_hz <= 160
            or not 330 <= self.sound_speed_m_s <= 350
            or not 1.0 <= self.density_kg_m3 <= 1.4
            or not 0 <= self.wall_admittance <= 0.15
            or not 0.08 <= self.bulk_loss <= 0.3
            or not 0.001 <= self.source_pa_m2 <= 0.02
        ):
            raise ValueError("Outside low-amplitude civil indoor audible benchmark")
        if (
            any(not isinstance(n, int) or n < 6 or n > 80 for n in (self.nx, self.ny, self.nz))
            or self.nx * self.ny * self.nz > 200000
        ):
            raise ValueError("Unsupported mesh")
        if self.manufactured and self.wall_admittance != 0:
            raise ValueError("Independent rigid-wall cosine control requires zero wall admittance")

    @property
    def k(self):
        return 2 * np.pi * self.frequency_hz / self.sound_speed_m_s


def mesh(c):
    c.validate()
    L = np.array([c.length_m, c.width_m, c.height_m])
    n = (c.nx, c.ny, c.nz)
    h = L / np.array(n)
    points = np.stack(
        np.meshgrid(*[(np.arange(a) + 0.5) * b for a, b in zip(n, h, strict=True)], indexing="ij"),
        axis=-1,
    )
    mode = np.prod(np.cos(np.pi * points / L), axis=-1)
    if c.manufactured:
        # Independent exact homogeneous Neumann eigenfunction + constant.
        v = c.source_pa_m2
        exact = v * (1 + 0.6 * mode)
        eigen = np.sum((np.pi / L) ** 2)
        m = -(c.k**2) + 1j * c.bulk_loss * c.k**2
        source = v * (m + 0.6 * (eigen + m) * mode)
    else:
        exact = None
        source = c.source_pa_m2 * (1 + 0.6 * mode).astype(complex)
    return points, h, source, exact


def coefficients(c, h):
    volume = np.prod(h)
    g = volume / h**2
    # face value recovered by exact linear cell-half-segment Robin balance.
    adm = 1j * c.k * c.wall_admittance * (volume / h) / (1 + 1j * c.k * c.wall_admittance * h / 2)
    return g, adm


def solve(c):
    q, h, f, exact = mesh(c)
    shape = f.shape
    vol = np.prod(h)
    ids = np.arange(f.size).reshape(shape)
    diag = np.full(shape, (-(c.k**2) + 1j * c.bulk_loss * c.k**2) * vol, complex)
    G, B = coefficients(c, h)
    rows = []
    cols = []
    vals = []
    for axis in range(3):
        i = np.moveaxis(ids, axis, 0)
        d = np.moveaxis(diag, axis, 0)
        d[:-1] += G[axis]
        d[1:] += G[axis]
        d[0] += B[axis]
        d[-1] += B[axis]
        rows.extend([i[:-1].ravel(), i[1:].ravel()])
        cols.extend([i[1:].ravel(), i[:-1].ravel()])
        vals.extend([np.full(i[:-1].size, -G[axis])] * 2)
    rows.append(ids.ravel())
    cols.append(ids.ravel())
    vals.append(diag.ravel())
    A = coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(f.size, f.size)
    ).tocsr()
    p = spsolve(A, (f * vol).ravel()).reshape(shape)
    if not np.all(np.isfinite(p)) or np.max(abs(p)) > 0.1:
        raise ValueError("Outside low-amplitude linear room pressure exercise")
    F, W = flux(c, h, p)
    return dict(
        centers_m=q,
        spacing_m=h,
        source_pa_m2=f,
        pressure_rms_pa=p,
        flux_x_pa_m=F[0],
        flux_y_pa_m=F[1],
        flux_z_pa_m=F[2],
        wall_x_rms_pa=W[0],
        wall_y_rms_pa=W[1],
        wall_z_rms_pa=W[2],
    )


def flux(c, h, p):
    G, B = coefficients(c, h)
    F = []
    W = []
    for axis in range(3):
        z = np.moveaxis(p, axis, 0)
        f = np.zeros((z.shape[0] + 1, *z.shape[1:]), complex)
        f[1:-1] = G[axis] * (z[:-1] - z[1:])
        f[0] = -B[axis] * z[0]
        f[-1] = B[axis] * z[-1]
        w = np.stack((z[0], z[-1])) / (1 + 1j * c.k * c.wall_admittance * h[axis] / 2)
        F.append(np.moveaxis(f, 0, axis))
        W.append(w)
    return F, W


def ledger(c, p):
    q, h, f, exact = mesh(c)
    vol = np.prod(h)
    if p.shape != f.shape or not np.all(np.isfinite(p)):
        raise ValueError("Invalid native/scalar pressure")
    F, W = flux(c, h, p)
    m = -(c.k**2) + 1j * c.bulk_loss * c.k**2
    div = sum(np.diff(a, axis=i) for i, a in enumerate(F))
    defect = div + m * p * vol - f * vol
    norm = max(float(np.sum(abs(f * vol)) + np.sum(abs(m * p * vol))), 1e-30)
    omega = 2 * np.pi * c.frequency_hz
    # RMS pressure phasor passive dissipation, energy units W.
    input_w = float(np.imag(np.sum(np.conj(p) * f) * vol) / (omega * c.density_kg_m3))
    bulk_w = float(c.bulk_loss * c.k**2 * np.sum(abs(p) ** 2) * vol / (omega * c.density_kg_m3))
    wall_w = float(
        sum(c.k * c.wall_admittance * np.sum(abs(a) ** 2) * (vol / h[i]) for i, a in enumerate(W))
        / (omega * c.density_kg_m3)
    )
    boundary_sum = sum(
        np.sum(np.take(a, -1, axis=i)) - np.sum(np.take(a, 0, axis=i)) for i, a in enumerate(F)
    )
    G, B = coefficients(c, h)
    grad = float(sum(G[i] * np.sum(abs(np.diff(p, axis=i)) ** 2) for i in range(3)))
    wall_term = sum(B[i] * np.sum(abs(np.take(p, [0, -1], axis=i)) ** 2) for i in range(3))
    lhs = grad + wall_term + m * vol * np.sum(abs(p) ** 2)
    rhs = vol * np.sum(np.conj(p) * f)
    d = {
        "local_helmholtz_relative": float(np.sum(abs(defect)) / norm),
        "global_flux_relative": float(abs(boundary_sum + np.sum(m * p - f) * vol) / norm),
        "complex_identity_relative": float(abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-30)),
        "passive_power_relative": abs(input_w - bulk_w - wall_w)
        / max(abs(input_w), bulk_w + wall_w, 1e-30),
        "negative_dissipation_w": max(0, -bulk_w, -wall_w),
        "pressure_rms_max_pa": float(np.max(abs(p))),
        "pressure_rms_mean_pa": float(np.sqrt(np.mean(abs(p) ** 2))),
        "pressure_scope_excess_pa": float(max(0, np.max(abs(p)) - 0.1)),
        "source_work_w": input_w,
        "bulk_dissipation_w": bulk_w,
        "wall_dissipation_w": wall_w,
    }
    if exact is not None:
        d["analytic_relative_l2"] = float(np.linalg.norm(p - exact) / np.linalg.norm(exact))
    return d


def audit(c, r):
    q, h, f, _ = mesh(c)
    for k, v in (("centers_m", q), ("spacing_m", h), ("source_pa_m2", f)):
        if not np.array_equal(r[k], v):
            raise ValueError("Native geometry/source mismatch")
    p = r["pressure_rms_pa"]
    F, W = flux(c, h, p)
    d = ledger(c, p)
    pairs = zip(
        (
            "flux_x_pa_m",
            "flux_y_pa_m",
            "flux_z_pa_m",
            "wall_x_rms_pa",
            "wall_y_rms_pa",
            "wall_z_rms_pa",
        ),
        [*F, *W],
        strict=True,
    )
    d["face_archive_relative"] = float(
        max(np.linalg.norm(r[k] - v) / max(np.linalg.norm(v), 1e-30) for k, v in pairs)
    )
    return d
