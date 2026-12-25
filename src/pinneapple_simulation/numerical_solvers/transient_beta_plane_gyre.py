"""Idealized transient linear barotropic beta-plane gyre on a rectangular basin.

Equation in SI: d_t (lap psi) + beta psi_x + r lap psi = curl(tau)/(rho H).
Its steady limit is the existing Stommel contract, but this is a distinct
transient idealized mathematical model: no nonlinear vorticity advection,
stratification, coast/bathymetry, ocean forecast or field calibration.
"""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

LIMITATIONS = (
    "Idealized rectangular constant-depth linear barotropic beta-plane "
    "vorticity equation, Rayleigh drag, prescribed wind curl and psi=0 "
    "impermeable walls. No nonlinear advection, stratification, real ocean "
    "geometry, climate forecast, field or operational validation."
)


@dataclass(frozen=True)
class TransientGyreConfig:
    length_m: float = 8e5
    width_m: float = 5e5
    beta_m_inv_s_inv: float = 1.5e-11
    friction_s_inv: float = 1e-6
    wind_stress_pa: float = 0.1
    density_kg_m3: float = 1025.0
    depth_m: float = 500.0
    duration_days: float = 18.0
    step_fraction: float = 0.55
    initial_amplitude: float = -0.04
    nx: int = 65
    ny: int = 33
    n_steps: int = 40

    def validate(self):
        vals = (
            self.length_m,
            self.width_m,
            self.friction_s_inv,
            self.wind_stress_pa,
            self.density_kg_m3,
            self.depth_m,
            self.duration_days,
        )
        if not all(np.isfinite(v) and v > 0 for v in vals):
            raise ValueError("Finite positive idealized basin parameters required")
        if (
            not np.isfinite(self.beta_m_inv_s_inv)
            or not 0 <= self.beta_m_inv_s_inv * self.length_m / self.friction_s_inv <= 30
        ):
            raise ValueError("Idealized beta/friction scale outside reference scope")
        if (
            not 0.35 <= self.width_m / self.length_m <= 1.2
            or not 0 < self.step_fraction <= 1
            or not np.isfinite(self.initial_amplitude)
            or abs(self.initial_amplitude) > 0.2
        ):
            raise ValueError("Outside declared idealized basin/initial condition scope")
        if (
            type(self.nx) is not int
            or type(self.ny) is not int
            or min(self.nx, self.ny) < 9
            or self.nx * self.ny > 100000
        ):
            raise ValueError("Invalid basin grid")
        if (
            type(self.n_steps) is not int
            or not 8 <= self.n_steps <= 1000
            or self.n_steps % 4
            or self.n_steps * self.nx * self.ny > 12000000
        ):
            raise ValueError("Finite event-aligned time history required")

    def scales(self):
        self.validate()
        F = self.wind_stress_pa * np.pi / self.width_m / (self.density_kg_m3 * self.depth_m)
        P = F * self.length_m**2 / self.friction_s_inv
        return F, P, self.beta_m_inv_s_inv * self.length_m / self.friction_s_inv


def grid(c):
    c.validate()
    x = np.linspace(0, c.length_m, c.nx)
    y = np.linspace(0, c.width_m, c.ny)
    t = np.linspace(0, c.duration_days * 86400, c.n_steps + 1)
    dx = 1 / (c.nx - 1)
    dy = (c.width_m / c.length_m) / (c.ny - 1)
    return x, y, t, dx, dy


def operators(c):
    x, y, t, dx, dy = grid(c)
    nx, ny = c.nx - 2, c.ny - 2
    Kx = sparse.diags((-np.ones(nx - 1), 2 * np.ones(nx), -np.ones(nx - 1)), (-1, 0, 1)) / dx**2
    Ky = sparse.diags((-np.ones(ny - 1), 2 * np.ones(ny), -np.ones(ny - 1)), (-1, 0, 1)) / dy**2
    K = sparse.kron(Kx, sparse.eye(ny)) + sparse.kron(sparse.eye(nx), Ky)
    Dx = sparse.diags((-np.ones(nx - 1), np.ones(nx - 1)), (-1, 1)) / (2 * dx)
    D = sparse.kron(Dx, sparse.eye(ny))
    return K.tocsr(), D.tocsr()


def mode(c):
    x, y, *_ = grid(c)
    X, Y = np.meshgrid(x / c.length_m, y / c.width_m, indexing="ij")
    m = np.sin(np.pi * X) * np.sin(np.pi * Y)
    m[[0, -1], :] = 0.0
    m[:, [0, -1]] = 0.0
    return m


def exact_manufactured(c):
    _, _, t, _, _ = grid(c)
    return c.initial_amplitude * np.exp(-0.6 * c.friction_s_inv * t[:, None, None]) * mode(c)[None]


def forcing(c, manufactured=False):
    x, y, t, _, _ = grid(c)
    X, Y = np.meshgrid(x / c.length_m, y / c.width_m, indexing="ij")
    mid = (t[:-1] + t[1:]) * 0.5 * c.friction_s_inv
    if manufactured:
        # Continuous manufactured forcing, not a discrete residual source:
        # psi=A exp(-.6 tau) sin(pi X) sin(pi Y/ratio).
        alpha = c.initial_amplitude * np.exp(-0.6 * mid)
        eig = np.pi**2 * (1 + (c.length_m / c.width_m) ** 2)
        b = c.scales()[2]
        f = -0.4 * eig * np.sin(np.pi * X) * np.sin(np.pi * Y) + b * np.pi * np.cos(
            np.pi * X
        ) * np.sin(np.pi * Y)
        return alpha[:, None, None] * f[None]
    levels = np.zeros(c.n_steps)
    levels[: c.n_steps // 4] = 1.0
    levels[c.n_steps // 4 : c.n_steps // 2] = c.step_fraction
    return levels[:, None, None] * np.sin(np.pi * Y)[None]


def _derived(c, psi):
    _, _, _, dx, dy = grid(c)
    _, P, _ = c.scales()
    vort = (psi[:, 2:, 1:-1] - 2 * psi[:, 1:-1, 1:-1] + psi[:, :-2, 1:-1]) / dx**2 + (
        psi[:, 1:-1, 2:] - 2 * psi[:, 1:-1, 1:-1] + psi[:, 1:-1, :-2]
    ) / dy**2
    u = -np.diff(psi, axis=2) / dy * P / c.length_m
    v = np.diff(psi, axis=1) / dx * P / c.length_m
    return vort * P / c.length_m**2, u, v


def solve(c=TransientGyreConfig(), *, manufactured=False):
    x, y, t, dx, dy = grid(c)
    K, D = operators(c)
    B = c.scales()[2]
    f = forcing(c, manufactured)
    dt = c.friction_s_inv * (t[1] - t[0])
    # K dpsi/dtau + K psi - B Dx psi = -F.
    A = K / dt + 0.5 * (K - B * D)
    R = K / dt - 0.5 * (K - B * D)
    fac = splu(A.tocsc())
    psi = np.zeros((len(t), c.nx, c.ny))
    psi[0] = c.initial_amplitude * mode(c)
    for i in range(c.n_steps):
        p = fac.solve(R @ psi[i, 1:-1, 1:-1].ravel() - f[i, 1:-1, 1:-1].ravel())
        psi[i + 1, 1:-1, 1:-1] = p.reshape(c.nx - 2, c.ny - 2)
    if not np.isfinite(psi).all():
        raise RuntimeError("Nonfinite idealized beta-plane solution")
    zeta, u, v = _derived(c, psi)
    return {
        "x_m": x,
        "y_m": y,
        "time_s": t,
        "psi_dimensionless": psi,
        "forcing_mid_dimensionless": f,
        "vorticity_interior_s_inv": zeta,
        "u_face_m_s": u,
        "v_face_m_s": v,
    }


def audit(c, r, *, manufactured=False):
    x, y, t, dx, dy = grid(c)
    for k, a in (("x_m", x), ("y_m", y), ("time_s", t)):
        if not np.array_equal(r[k], a):
            raise ValueError("Native basin/time grid mismatch")
    p = np.asarray(r["psi_dimensionless"])
    f = np.asarray(r["forcing_mid_dimensionless"])
    if (
        p.shape != (len(t), c.nx, c.ny)
        or not np.isfinite(p).all()
        or not np.array_equal(f, forcing(c, manufactured))
    ):
        raise ValueError("Invalid native streamfunction/forcing values")
    if not np.array_equal(p[0], c.initial_amplitude * mode(c)):
        raise ValueError("Initial condition mismatch")
    boundary = float(max(np.max(abs(p[:, [0, -1], :])), np.max(abs(p[:, :, [0, -1]]))))
    _, P, B = c.scales()
    vort, u, v = _derived(c, p)
    z = np.asarray(r["vorticity_interior_s_inv"])
    uf = np.asarray(r["u_face_m_s"])
    vf = np.asarray(r["v_face_m_s"])
    for a, b in ((z, vort), (uf, u), (vf, v)):
        if a.shape != b.shape or not np.isfinite(a).all():
            raise ValueError("Invalid native transport/vorticity array")
    replay = max(
        float(np.max(abs(z - vort)) / (P / c.length_m**2)),
        float(np.max(abs(uf - u)) / (P / c.length_m)),
        float(np.max(abs(vf - v)) / (P / c.length_m)),
    )
    # Exact cell-wall normal transport cancellation from stored face velocities.
    div = np.diff(uf, axis=1) / (dx * c.length_m) + np.diff(vf, axis=2) / (dy * c.length_m)
    div_scaled = float(np.max(abs(div)) / (P / c.length_m**2))
    wall = float(
        max(np.max(abs(uf[:, [0, -1], :])), np.max(abs(vf[:, :, [0, -1]]))) / (P / c.length_m)
    )
    zbar = z / (P / c.length_m**2)
    mid = 0.5 * (p[:-1] + p[1:])
    zmid = 0.5 * (zbar[:-1] + zbar[1:])
    dt = np.diff(t) * c.friction_s_inv
    # Independent centered beta derivative, no reuse of assembled matrix.
    beta = B * (mid[:, 2:, 1:-1] - mid[:, :-2, 1:-1]) / (2 * dx)
    residual = np.diff(zbar, axis=0) / dt[:, None, None] + zmid + beta - f[:, 1:-1, 1:-1]
    eq_scale = max(np.max(abs(zmid)), np.max(abs(f)), np.max(abs(beta)), 1e-30)
    local = float(np.max(abs(residual)) / eq_scale)
    gamma = np.sum(zbar, axis=(1, 2)) * dx * dy
    inc = dt * dx * dy * np.sum(f[:, 1:-1, 1:-1] - zmid - beta, axis=(1, 2))
    gscale = max(float(np.max(np.sum(abs(zbar), axis=(1, 2)) * dx * dy)), 1e-30)
    circulation = float(np.max(abs(np.diff(gamma) - inc)) / gscale)
    net_circulation = float(abs(gamma[-1] - gamma[0] - np.sum(inc)) / gscale)

    # Independent edge gradient norm equals the discrete Dirichlet energy.
    def norm(q):
        return (
            dx
            * dy
            * (
                np.sum(np.diff(q, axis=1) ** 2, axis=(1, 2)) / dx**2
                + np.sum(np.diff(q, axis=2) ** 2, axis=(1, 2)) / dy**2
            )
        )

    energy_scale = c.density_kg_m3 * c.depth_m * P**2
    E = 0.5 * norm(p) * energy_scale
    diss = dt * norm(mid) * energy_scale
    work = -dt * dx * dy * np.sum(mid[:, 1:-1, 1:-1] * f[:, 1:-1, 1:-1], axis=(1, 2)) * energy_scale
    # Beta contribution vanishes for zero walls with skew centered derivative.
    beta_work = dt * dx * dy * np.sum(mid[:, 1:-1, 1:-1] * beta, axis=(1, 2)) * energy_scale
    es = max(np.max(E), np.sum(abs(work)), 1e-30)
    energy_local = float(np.max(abs(np.diff(E) + diss - work - beta_work)) / es)
    energy_global = float(abs(E[-1] - E[0] + np.sum(diss) - np.sum(work) - np.sum(beta_work)) / es)
    d = {
        "nodes": int(c.nx * c.ny),
        "interior_dofs": int((c.nx - 2) * (c.ny - 2)),
        "steps": c.n_steps,
        "boundary_psi_relative": boundary,
        "native_field_replay_relative": replay,
        "transport_divergence_scaled": div_scaled,
        "wall_normal_velocity_scaled": wall,
        "vorticity_equation_relative": local,
        "circulation_step_relative": circulation,
        "circulation_global_relative": net_circulation,
        "energy_step_relative": energy_local,
        "energy_global_relative": energy_global,
        "beta_work_relative": float(np.sum(abs(beta_work)) / es),
        "initial_energy_j": float(E[0]),
        "final_energy_j": float(E[-1]),
        "wind_work_j": float(np.sum(work)),
        "friction_dissipation_j": float(np.sum(diss)),
        "peak_abs_psi_m2_s": float(np.max(abs(p)) * P),
        "final_abs_psi_m2_s": float(np.max(abs(p[-1])) * P),
        "peak_face_speed_m_s": float(max(np.max(abs(uf)), np.max(abs(vf)))),
        "final_circulation_m2_s": float(gamma[-1] * P),
    }
    if manufactured:
        exact = exact_manufactured(c)
        d["manufactured_relative_l2"] = float(
            np.linalg.norm(p - exact) / max(np.linalg.norm(exact), 1e-30)
        )
    return d
