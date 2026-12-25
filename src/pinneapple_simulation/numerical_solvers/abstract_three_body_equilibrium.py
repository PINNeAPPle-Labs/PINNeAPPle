"""Short dimensionless academic three-body equilibrium perturbation exercise.

No real bodies, mission planning, navigation, transfers, targeting or controls.
Only fixed small perturbations near the abstract upper equilateral equilibrium
are supported. The independent high-accuracy integration is for verification.
"""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

LIMITATIONS = (
    "Abstract dimensionless point-mass exercise; short local equilibrium perturbations only. "
    "Not a navigation, mission-design, targeting or flight-control tool. "
    "No real ephemerides or units, collision treatment, transfers or optimization."
)


@dataclass(frozen=True)
class EquilibriumConfig:
    mass_fraction: float = 0.027
    dx: float = 0.012
    dy: float = -0.009
    duration: float = 2.0
    n_steps: int = 80

    def validate(self):
        if not np.all(np.isfinite([self.mass_fraction, self.dx, self.dy, self.duration])):
            raise ValueError("Finite dimensionless inputs required")
        if not (
            0.020 <= self.mass_fraction <= 0.035
            and abs(self.dx) <= 0.025
            and abs(self.dy) <= 0.025
            and 0.25 <= self.duration <= 2.5
            and isinstance(self.n_steps, int)
            and 16 <= self.n_steps <= 4096
        ):
            raise ValueError("Outside the short local academic benchmark scope")


def equilibrium(c):
    return np.array([0.5 - c.mass_fraction, np.sqrt(3) / 2, 0.0, 0.0])


def initial(c):
    return np.array([c.dx, c.dy, 0.0, 0.0])


def rhs(c, q):
    x, y, u, v = np.asarray(q) + equilibrium(c)
    mu = c.mass_fraction
    r1 = np.hypot(x + mu, y)
    r2 = np.hypot(x + mu - 1, y)
    return np.array(
        [
            u,
            v,
            2 * v + x - (1 - mu) * (x + mu) / r1**3 - mu * (x + mu - 1) / r2**3,
            -2 * u + y - (1 - mu) * y / r1**3 - mu * y / r2**3,
        ]
    )


def jacobi(c, q):
    x, y, u, v = (np.asarray(q) + equilibrium(c)).T
    m = c.mass_fraction
    return (
        x * x
        + y * y
        + 2 * ((1 - m) / np.hypot(x + m, y) + m / np.hypot(x + m - 1, y))
        - u * u
        - v * v
    )


def solve(c):
    c.validate()
    t = np.linspace(0, c.duration, c.n_steps + 1)
    h = t[1]
    q = np.empty((len(t), 4))
    q[0] = initial(c)
    for i in range(c.n_steps):
        a = q[i]
        b = a + h * rhs(c, a)
        for _ in range(100):
            z = a + h * rhs(c, (a + b) / 2)
            if np.max(abs(z - b)) < 2e-15:
                b = z
                break
            b = z
        else:
            raise ValueError("Midpoint solve failed")
        if not np.all(np.isfinite(b)) or np.linalg.norm(b[:2]) > 0.20:
            raise ValueError("State left the local equilibrium experiment")
        q[i + 1] = b
    return {"time": t, "state": q, "jacobi": jacobi(c, q)}


def independent_reference(c, t):
    c.validate()
    m = c.mass_fraction
    e = equilibrium(c)
    # Independently written Cartesian vector form, then subtract the
    # equilibrium to avoid training on the large nearly constant offset.
    prim = np.array([[-m, 0.0], [1 - m, 0.0]])
    weights = np.array([1 - m, m])

    def f(_, z):
        deltas = z[:2] - prim
        g = -(weights / np.linalg.norm(deltas, axis=1) ** 3) @ deltas
        return np.r_[z[2:], z[:2] + g + 2 * np.array([z[3], -z[2]])]

    r = solve_ivp(
        f, (0, c.duration), e + initial(c), t_eval=t, method="DOP853", rtol=2e-13, atol=2e-15
    )
    if not r.success:
        raise ValueError(r.message)
    return r.y.T - e


def audit(c, r):
    c.validate()
    t = np.asarray(r["time"])
    q = np.asarray(r["state"])
    if (
        q.shape != (c.n_steps + 1, 4)
        or not np.all(np.isfinite(q))
        or not np.array_equal(t, np.linspace(0, c.duration, c.n_steps + 1))
    ):
        raise ValueError("Time/state archive mismatch")
    C = jacobi(c, q)
    ref = independent_reference(c, t)
    h = t[1]
    defect = (q[1:] - q[:-1]) / h - np.array([rhs(c, z) for z in (q[1:] + q[:-1]) / 2])
    scale = max(np.linalg.norm(initial(c)), 0.01)
    return {
        "initial_relative": float(np.linalg.norm(q[0] - initial(c)) / scale),
        "midpoint_residual_scaled": float(np.max(abs(defect)) / scale),
        "jacobi_archive_error": float(np.max(abs(C - r["jacobi"]))),
        "jacobi_drift_absolute": float(np.max(abs(C - C[0]))),
        "jacobi_drift_scaled": float(np.max(abs(C - C[0])) / scale**2),
        "reference_relative_l2": float(np.linalg.norm(q - ref) / max(np.linalg.norm(ref), 1e-12)),
        "peak_displacement": float(np.max(np.linalg.norm(q[:, :2], axis=1))),
        "peak_speed": float(np.max(np.linalg.norm(q[:, 2:], axis=1))),
    }
