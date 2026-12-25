"""Pure academic dimensionless periodic square Taylor–Green vortex FDM."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class VortexConfig:
    length: float = 2 * np.pi
    amplitude: float = 0.6
    nu: float = 0.08
    duration: float = 0.8
    n: int = 32
    steps: int = 80

    def __post_init__(self):
        if (
            not np.isfinite([self.length, self.amplitude, self.nu, self.duration]).all()
            or not (
                4 <= self.length <= 8
                and 0.1 <= self.amplitude <= 1
                and 0.02 <= self.nu <= 0.2
                and 0.1 <= self.duration <= 1.5
            )
            or not all(isinstance(v, int) and 4 <= v <= 512 for v in (self.n, self.steps))
        ):
            raise ValueError("Invalid academic periodic vortex")
        h = self.length / self.n
        dt = self.duration / self.steps
        if 2 * self.amplitude * dt / h > 0.5 or 4 * self.nu * dt / h**2 > 0.7:
            raise ValueError("Explicit periodic discretization outside declared stability screen")


def grid(c):
    x = np.arange(c.n) * c.length / c.n
    return np.meshgrid(x, x, indexing="xy")


def dx(a, h):
    return (np.roll(a, -1, axis=1) - np.roll(a, 1, axis=1)) / (2 * h)


def dy(a, h):
    return (np.roll(a, -1, axis=0) - np.roll(a, 1, axis=0)) / (2 * h)


def lap(a, h):
    return (
        np.roll(a, -1, 0) + np.roll(a, 1, 0) + np.roll(a, -1, 1) + np.roll(a, 1, 1) - 4 * a
    ) / h**2


def poisson(rhs, h):
    # Discrete periodic five-point Laplacian, zero mean gauge.
    n = rhs.shape[0]
    freq = 2 * np.pi * np.fft.fftfreq(n)
    lam = (2 * np.cos(freq[:, None]) + 2 * np.cos(freq[None, :]) - 4) / h**2
    lam[0, 0] = 1.0
    a = np.fft.fft2(rhs) / lam
    a[0, 0] = 0
    return np.fft.ifft2(a).real


def jacobian(a, b, h):
    # Three conservative discrete forms, skew average (Arakawa).
    j1 = dx(a, h) * dy(b, h) - dy(a, h) * dx(b, h)
    j2 = dx(a * dy(b, h), h) - dy(a * dx(b, h), h)
    j3 = dy(b * dx(a, h), h) - dx(b * dy(a, h), h)
    return (j1 + j2 + j3) / 3


def velocity_pressure(w, h):
    psi = poisson(-w, h)
    u = dy(psi, h)
    v = -dx(psi, h)
    source = -(dx(u, h) ** 2 + 2 * dy(u, h) * dx(v, h) + dy(v, h) ** 2)
    p = poisson(source - source.mean(), h)
    return psi, u, v, p


def exact(c, t):
    x, y = grid(c)
    k = 2 * np.pi / c.length
    amp = c.amplitude * np.exp(-2 * c.nu * k * k * t)
    u = amp * np.sin(k * x) * np.cos(k * y)
    v = -amp * np.cos(k * x) * np.sin(k * y)
    p = amp**2 / 4 * (np.cos(2 * k * x) + np.cos(2 * k * y))
    return u, v, p


def solve(c):
    x, y = grid(c)
    h = c.length / c.n
    k = 2 * np.pi / c.length
    dt = c.duration / c.steps
    # Independently prescribed continuous vorticity initial condition.
    w = 2 * c.amplitude * k * np.sin(k * x) * np.sin(k * y)
    times = np.linspace(0, c.duration, c.steps + 1)
    hist = [w.copy()]

    def rhs(q):
        psi = poisson(-q, h)
        return jacobian(psi, q, h) + c.nu * lap(q, h)

    for _ in range(c.steps):
        a = rhs(w)
        b = rhs(w + 0.5 * dt * a)
        d = rhs(w + 0.5 * dt * b)
        e = rhs(w + dt * d)
        w = w + dt * (a + 2 * b + 2 * d + e) / 6
        hist.append(w.copy())
    hist = np.array(hist)
    psi, u, v, p = velocity_pressure(w, h)
    return {
        "x": x,
        "y": y,
        "times": times,
        "vorticity_history": hist,
        "streamfunction": psi,
        "u": u,
        "v": v,
        "pressure": p,
    }


def diagnostics(c, u, v, p):
    h = c.length / c.n
    if any(a.shape != (c.n, c.n) or not np.isfinite(a).all() for a in (u, v, p)):
        raise ValueError("Complete finite periodic field required")
    ue, ve, pe = exact(c, c.duration)
    q = -(dx(u, h) ** 2 + 2 * dy(u, h) * dx(v, h) + dy(v, h) ** 2)
    q -= q.mean()
    return {
        "velocity_relative_l2": float(
            np.linalg.norm(np.stack((u - ue, v - ve))) / np.linalg.norm(np.stack((ue, ve)))
        ),
        "pressure_relative_l2": float(np.linalg.norm(p - pe) / np.linalg.norm(pe)),
        "divergence_relative": float(np.max(abs(dx(u, h) + dy(v, h))) / (c.amplitude / c.length)),
        "pressure_poisson_relative": float(
            np.linalg.norm(lap(p, h) - q) / max(np.linalg.norm(q), 1e-12)
        ),
        "mean_velocity_scaled": float(max(abs(u.mean()), abs(v.mean())) / c.amplitude),
        "pressure_gauge_scaled": float(abs(p.mean()) / c.amplitude**2),
        "kinetic_energy": float(0.5 * np.mean(u * u + v * v)),
    }


def audit(c, r):
    x, y = grid(c)
    h = c.length / c.n
    k = 2 * np.pi / c.length
    w = r["vorticity_history"]
    times = r["times"]
    if (
        not np.array_equal(r["x"], x)
        or not np.array_equal(r["y"], y)
        or not np.array_equal(times, np.linspace(0, c.duration, c.steps + 1))
        or w.shape != (c.steps + 1, c.n, c.n)
        or not np.isfinite(w).all()
    ):
        raise ValueError("Invalid archived periodic history")
    w0 = 2 * c.amplitude * k * np.sin(k * x) * np.sin(k * y)
    if not np.array_equal(w[0], w0):
        raise ValueError("Initial vorticity mismatch")
    for key, val in zip(
        ("streamfunction", "u", "v", "pressure"), velocity_pressure(w[-1], h), strict=True
    ):
        if not np.allclose(r[key], val, rtol=1e-10, atol=1e-12):
            raise ValueError(f"Archived {key} mismatch")
    d = diagnostics(c, r["u"], r["v"], r["pressure"])
    # For this single Laplacian eigenmode, Arakawa convection is exactly zero.
    # Independent semidiscrete exponential vs RK4; no use of solution in reference.
    lam = -8 * np.sin(np.pi / c.n) ** 2 / h**2
    semidiscrete = np.exp(c.nu * lam * times[:, None, None]) * w0
    d["semidiscrete_relative_l2"] = float(
        np.linalg.norm(w[-1] - semidiscrete[-1]) / np.linalg.norm(semidiscrete[-1])
    )
    d["trajectory_relative_l2"] = float(
        np.linalg.norm(w - semidiscrete) / np.linalg.norm(semidiscrete)
    )
    d["circulation_scaled"] = float(np.max(abs(w.mean(axis=(1, 2)))) / (2 * c.amplitude * k))
    en = 0.5 * np.mean(w * w, axis=(1, 2))
    d["enstrophy_increase_scaled"] = max(0.0, float(np.max(np.diff(en))) / en[0])
    d["enstrophy_decay_error"] = float(abs(en[-1] / en[0] - np.exp(2 * c.nu * lam * c.duration)))
    return d
