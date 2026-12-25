"""Pure low-amplitude dimensionless 3D scalar wave calibration box.

Homogeneous mathematical Dirichlet boundaries and synthetic separated
modes; no hardware, source array, detection, audio, treatment, sonar,
blast, operational application or actual acoustic material calibration.
"""

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class WaveBoxConfig:
    Lx: float = 1.0
    Ly: float = 0.9
    Lz: float = 1.1
    c: float = 1.0
    amplitude: float = 0.08
    secondary: float = 0.02
    initial_velocity: float = 0.05
    duration: float = 0.4
    n: int = 12
    cfl: float = 0.6

    def __post_init__(self):
        if (
            not np.isfinite(list(asdict(self).values())).all()
            or not all(0.7 <= x <= 1.4 for x in (self.Lx, self.Ly, self.Lz))
            or not 0.75 <= self.c <= 1.25
            or not 0 <= self.amplitude <= 0.12
            or abs(self.secondary) > 0.04
            or abs(self.initial_velocity) > 0.12
            or not 0.15 <= self.duration <= 0.65
            or not isinstance(self.n, int)
            or not 4 <= self.n <= 32
            or not 0.04 <= self.cfl <= 0.8
        ):
            raise ValueError("Outside bounded pure mathematical scalar wave box")


def axes(c):
    return tuple(np.linspace(0, L, c.n + 1) for L in (c.Lx, c.Ly, c.Lz))


def setup(c):
    e = axes(c)
    h = np.array([a[1] - a[0] for a in e])
    steps = int(np.ceil(c.duration * c.c * np.sqrt(np.sum(1 / h**2)) / c.cfl))
    times = np.linspace(0, c.duration, steps + 1)
    return e, h, times


def basis(c, m):
    e = axes(c)
    s = [np.sin(k * np.pi * x / L) for x, L, k in zip(e, (c.Lx, c.Ly, c.Lz), m, strict=True)]
    for v in s:
        v[[0, -1]] = 0
    return s[0][:, None, None] * s[1][None, :, None] * s[2][None, None, :]


def reference(c, t, *, discrete=False):
    e, h, _ = setup(c)
    out = np.zeros((c.n + 1,) * 3)
    for m, A, V in (
        ((1, 1, 1), c.amplitude, 0.0),
        ((2, 1, 1), c.secondary, 0.0),
        ((1, 2, 1), 0.0, c.initial_velocity),
    ):
        k = np.pi * np.array(m) / np.array((c.Lx, c.Ly, c.Lz))
        omega = c.c * np.sqrt(
            np.sum(4 * np.sin(0.5 * k * h) ** 2 / h**2) if discrete else np.sum(k * k)
        )
        out += basis(c, m) * (A * np.cos(omega * t) + V / omega * np.sin(omega * t))
    return out


def initial(c):
    return c.amplitude * basis(c, (1, 1, 1)) + c.secondary * basis(
        c, (2, 1, 1)
    ), c.initial_velocity * basis(c, (1, 2, 1))


def lap(u, h):
    out = np.zeros_like(u)
    center = u[1:-1, 1:-1, 1:-1]
    out[1:-1, 1:-1, 1:-1] = (
        (u[2:, 1:-1, 1:-1] - 2 * center + u[:-2, 1:-1, 1:-1]) / h[0] ** 2
        + (u[1:-1, 2:, 1:-1] - 2 * center + u[1:-1, :-2, 1:-1]) / h[1] ** 2
        + (u[1:-1, 1:-1, 2:] - 2 * center + u[1:-1, 1:-1, :-2]) / h[2] ** 2
    )
    return out


def energy(c, previous, current, v):
    _, h, _ = setup(c)
    vol = float(np.prod(h))
    grad = sum(
        float(np.sum(np.diff(previous, axis=i) * np.diff(current, axis=i))) / h[i] ** 2
        for i in range(3)
    )
    return 0.5 * vol * (float(np.sum(v * v)) + c.c * c.c * grad)


def solve(c):
    e, h, times = setup(c)
    dt = times[1] - times[0]
    u0, v0 = initial(c)
    u1 = u0 + dt * v0 + 0.5 * dt**2 * c.c**2 * lap(u0, h)
    H = [u0, u1]
    E = [energy(c, u0, u1, (u1 - u0) / dt)]
    for _ in range(1, len(times) - 1):
        nxt = 2 * H[-1] - H[-2] + dt * dt * c.c * c.c * lap(H[-1], h)
        E.append(energy(c, H[-1], nxt, (nxt - H[-1]) / dt))
        H.append(nxt)
    H = np.asarray(H)
    v = (H[-1] - H[-2]) / dt
    return dict(
        x=e[0],
        y=e[1],
        z=e[2],
        times=times,
        history=H,
        initial_velocity=v0,
        energy_history=np.asarray(E),
        velocity_half=v,
    )


def _boundary(a):
    return max(float(np.max(abs(np.take(a, [0, -1], axis=i)))) for i in range(3))


def diagnostics(c, u, v):
    _, h, times = setup(c)
    dt = times[1] - times[0]
    shape = (c.n + 1,) * 3
    if u.shape != shape or v.shape != shape or not np.isfinite(u).all() or not np.isfinite(v).all():
        raise ValueError("Complete finite mathematical box fields required")
    u0, v0 = initial(c)
    u1 = u0 + dt * v0 + 0.5 * dt * dt * c.c * c.c * lap(u0, h)
    E0 = energy(c, u0, u1, (u1 - u0) / dt)
    E = energy(c, u - dt * v, u, v)
    omega = c.c * np.pi * np.sqrt(sum(1 / L**2 for L in (c.Lx, c.Ly, c.Lz)))
    rc = reference(c, times[-1])
    vc = (rc - reference(c, times[-2])) / dt
    rd = reference(c, times[-1], discrete=True)
    vd = (rd - reference(c, times[-2], discrete=True)) / dt

    def rel(a, b, r, s):
        return float(
            np.sqrt(np.sum((a - r) ** 2) + np.sum((b - s) ** 2) / omega**2)
            / max(np.sqrt(np.sum(r * r) + np.sum(s * s) / omega**2), 1e-12)
        )

    return dict(
        continuum_relative_l2=rel(u, v, rc, vc),
        semidiscrete_relative_l2=rel(u, v, rd, vd),
        space_only_relative_l2=rel(rd, vd, rc, vc),
        energy_relative=abs(E - E0) / max(abs(E0), 1e-12),
        boundary_relative=max(_boundary(u), _boundary(v) / omega)
        / max(c.amplitude, abs(c.secondary), abs(c.initial_velocity) / omega, 1e-12),
        initial_half_energy=float(E0),
        final_half_energy=float(E),
        max_abs_scalar=float(np.max(abs(u))),
        dt=float(dt),
        steps=len(times) - 1,
    )


def audit(c, r):
    e, h, times = setup(c)
    dt = times[1] - times[0]
    H = r["history"]
    u0, v0 = initial(c)
    for k, a in (("x", e[0]), ("y", e[1]), ("z", e[2]), ("times", times), ("initial_velocity", v0)):
        if not np.array_equal(r[k], a):
            raise ValueError(f"Mathematical grid/initial archive mismatch {k}")
    if (
        H.shape != (len(times), c.n + 1, c.n + 1, c.n + 1)
        or not np.isfinite(H).all()
        or not np.array_equal(H[0], u0)
    ):
        raise ValueError("Native wave history mismatch")
    v = (H[-1] - H[-2]) / dt
    if not np.array_equal(v, r["velocity_half"]):
        raise ValueError("Native half-step velocity mismatch")
    E = np.array([energy(c, H[k], H[k + 1], (H[k + 1] - H[k]) / dt) for k in range(len(times) - 1)])
    if not np.array_equal(E, r["energy_history"]):
        raise ValueError("Native discrete energy archive mismatch")
    scale = max(c.amplitude, abs(c.secondary), abs(c.initial_velocity), 1e-12)
    first = np.max(abs(H[1] - u0 - dt * v0 - 0.5 * dt * dt * c.c * c.c * lap(u0, h))) / scale
    residual = max(
        float(np.max(abs(H[k + 1] - 2 * H[k] + H[k - 1] - dt * dt * c.c * c.c * lap(H[k], h))))
        / scale
        for k in range(1, len(times) - 1)
    )
    d = diagnostics(c, H[-1], v)
    d["native_energy_drift"] = float(np.max(abs(E - E[0])) / max(abs(E[0]), 1e-12))
    d["step_residual_relative"] = max(float(first), residual)
    return d
