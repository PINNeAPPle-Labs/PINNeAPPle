"""Dimensionless mathematical two-state exchange plus cumulative sink.

No clinical interpretation, medicine, dose, human data or dimensional conversion.
"""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import cumulative_simpson
from scipy.linalg import expm


@dataclass(frozen=True)
class TransferConfig:
    duration: float = 3.0
    k_ab: float = 0.6
    k_ba: float = 0.35
    k_sink: float = 0.25
    initial_a: float = 0.8
    steps: int = 128

    def __post_init__(self):
        if (
            not np.isfinite(
                [self.duration, self.k_ab, self.k_ba, self.k_sink, self.initial_a]
            ).all()
            or not (
                1 <= self.duration <= 6
                and 0 <= self.k_ab <= 2
                and 0 <= self.k_ba <= 2
                and 0 <= self.k_sink <= 2
                and 0 <= self.initial_a <= 1
            )
            or not isinstance(self.steps, int)
            or not 4 <= self.steps <= 4096
            or self.duration / self.steps * (self.k_ab + self.k_ba + self.k_sink) > 1.5
        ):
            raise ValueError("Invalid dimensionless mathematical exchange or explicit step size")


def matrix(c):
    return np.array([[-c.k_ab - c.k_sink, c.k_ba, 0], [c.k_ab, -c.k_ba, 0], [c.k_sink, 0, 0]])


def initial(c):
    return np.array([c.initial_a, 1 - c.initial_a, 0.0])


def exact(c, t):
    return np.stack([expm(matrix(c) * v) @ initial(c) for v in t])


def solve(c):
    t = np.linspace(0, c.duration, c.steps + 1)
    dt = c.duration / c.steps
    M = matrix(c)
    y = np.empty((len(t), 3))
    y[0] = initial(c)
    for i in range(c.steps):
        a = M @ y[i]
        b = M @ (y[i] + dt * a / 2)
        d = M @ (y[i] + dt * b / 2)
        e = M @ (y[i] + dt * d)
        y[i + 1] = y[i] + dt * (a + 2 * b + 2 * d + e) / 6
    return {"time": t, "states": y}


def diagnostics(c, t, y):
    if (
        y.shape != (len(t), 3)
        or not np.isfinite(y).all()
        or not np.array_equal(t, np.linspace(0, c.duration, c.steps + 1))
    ):
        raise ValueError("Complete finite mathematical exchange history required")
    # Independent continuous integrated identities; no state clipping.
    integral_a = cumulative_simpson(y[:, 0], x=t, initial=0.0)
    integral_b = cumulative_simpson(y[:, 1], x=t, initial=0.0)
    rhs = np.column_stack(
        (
            -(c.k_ab + c.k_sink) * integral_a + c.k_ba * integral_b,
            c.k_ab * integral_a - c.k_ba * integral_b,
            c.k_sink * integral_a,
        )
    )
    ref = exact(c, t)
    return {
        "total_mass_abs_error": float(np.max(abs(y.sum(axis=1) - 1))),
        "initial_abs_error": float(np.max(abs(y[0] - initial(c)))),
        "negative_violation": max(0.0, float(-y.min())),
        "upper_violation": max(0.0, float(y.max() - 1)),
        "sink_decrease_violation": max(0.0, float(-np.min(np.diff(y[:, 2])))),
        "live_increase_violation": max(0.0, float(np.max(np.diff(y[:, :2].sum(axis=1))))),
        "integrated_ode_max_abs_error": float(np.max(abs(y - initial(c) - rhs))),
        "matrix_exponential_relative_l2": float(np.linalg.norm(y - ref) / np.linalg.norm(ref)),
        "final_a": float(y[-1, 0]),
        "final_b": float(y[-1, 1]),
        "final_sink": float(y[-1, 2]),
    }


def audit(c, r):
    t, y = r["time"], r["states"]
    d = diagnostics(c, t, y)
    if c.k_ab == 0 and c.k_ba == 0:
        expected = c.initial_a * np.exp(-c.k_sink * t)
        d["one_state_exact_max_abs_error"] = float(np.max(abs(y[:, 0] - expected)))
    if c.k_sink == 0:
        d["zero_sink_abs_error"] = float(np.max(abs(y[:, 2])))
        rate = c.k_ab + c.k_ba
        equilibrium = c.k_ba / rate if rate else c.initial_a
        expected = equilibrium + (c.initial_a - equilibrium) * np.exp(-rate * t)
        d["closed_exchange_exact_max_abs_error"] = float(np.max(abs(y[:, 0] - expected)))
    return d
