"""Pure synthetic dimensionless three-state mathematical exchange.

No disease, pathogen, transmission optimization, forecasting, human data or
public-health interpretation. States and coefficients are abstract.
"""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import cumulative_simpson, solve_ivp


@dataclass(frozen=True)
class ExchangeConfig:
    duration: float = 3.0
    interaction: float = 0.7
    conversion: float = 0.35
    initial_a: float = 0.65
    initial_b: float = 0.25
    steps: int = 256

    def __post_init__(self):
        if (
            not np.isfinite(
                [self.duration, self.interaction, self.conversion, self.initial_a, self.initial_b]
            ).all()
            or not (
                1 <= self.duration <= 5
                and 0 <= self.interaction <= 1.5
                and 0 <= self.conversion <= 1.5
                and 0.2 <= self.initial_a <= 0.85
                and 0 <= self.initial_b <= 0.5
                and self.initial_a + self.initial_b <= 1
            )
            or not isinstance(self.steps, int)
            or not 4 <= self.steps <= 4096
            or self.duration / self.steps * max(self.interaction, self.conversion) > 1
        ):
            raise ValueError("Outside abstract positivity-preserving mathematical exchange scope")


def initial(c):
    return np.array([c.initial_a, c.initial_b, 1 - c.initial_a - c.initial_b])


def rhs(c, y):
    exchange = c.interaction * y[0] * y[1]
    converted = c.conversion * y[1]
    return np.array([-exchange, exchange - converted, converted])


def solve(c):
    t = np.linspace(0, c.duration, c.steps + 1)
    dt = c.duration / c.steps
    y = np.zeros((len(t), 3))
    y[0] = initial(c)
    for i in range(c.steps):
        a = y[i] + dt * rhs(c, y[i])
        b = 0.75 * y[i] + 0.25 * (a + dt * rhs(c, a))
        y[i + 1] = y[i] / 3 + 2 / 3 * (b + dt * rhs(c, b))
    return {"time": t, "states": y}


def reference(c, t):
    # Independent adaptive integrator, independently specified algebraic RHS.
    def f(_, y):
        a, b, z = y
        return (-c.interaction * a * b, c.interaction * a * b - c.conversion * b, c.conversion * b)

    sol = solve_ivp(
        f, (0, c.duration), initial(c), method="DOP853", rtol=2e-13, atol=2e-15, t_eval=t
    )
    if not sol.success:
        raise ValueError("Independent mathematical reference failed")
    return sol.y.T


def diagnostics(c, t, y):
    if (
        not np.array_equal(t, np.linspace(0, c.duration, c.steps + 1))
        or y.shape != (len(t), 3)
        or not np.isfinite(y).all()
    ):
        raise ValueError("Complete finite mathematical history required")
    w = c.interaction * cumulative_simpson(y[:, 0] * y[:, 1], x=t, initial=0)
    v = c.conversion * cumulative_simpson(y[:, 1], x=t, initial=0)
    expected = initial(c) + np.column_stack((-w, w - v, v))
    ref = reference(c, t)
    return {
        "mass_abs_error": float(np.max(abs(y.sum(axis=1) - 1))),
        "initial_abs_error": float(np.max(abs(y[0] - initial(c)))),
        "negative_violation": max(0.0, float(-y.min())),
        "upper_violation": max(0.0, float(y.max() - 1)),
        "a_increase_violation": max(0.0, float(np.max(np.diff(y[:, 0])))),
        "c_decrease_violation": max(0.0, float(-np.min(np.diff(y[:, 2])))),
        "integrated_identity_abs_error": float(np.max(abs(y - expected))),
        "adaptive_relative_l2": float(np.linalg.norm(y - ref) / np.linalg.norm(ref)),
        "final_a": float(y[-1, 0]),
        "final_b": float(y[-1, 1]),
        "final_c": float(y[-1, 2]),
    }


def audit(c, r):
    t, y = r["time"], r["states"]
    d = diagnostics(c, t, y)
    if c.interaction == 0:
        b = c.initial_b * np.exp(-c.conversion * t)
        ex = np.column_stack((np.full(len(t), c.initial_a), b, 1 - c.initial_a - b))
        d["analytic_limit_abs_error"] = float(np.max(abs(y - ex)))
    elif c.conversion == 0:
        total = c.initial_a + c.initial_b
        if c.initial_b == 0:
            a = np.full(len(t), c.initial_a)
        else:
            a = total / (1 + (c.initial_b / c.initial_a) * np.exp(c.interaction * total * t))
        ex = np.column_stack((a, total - a, np.full(len(t), 1 - total)))
        d["analytic_limit_abs_error"] = float(np.max(abs(y - ex)))
    if c.initial_b == 0:
        d["stationary_abs_error"] = float(np.max(abs(y - initial(c))))
    if np.min(y[:, 0]) > 0:
        inv = c.interaction * (y[:, 2] - y[0, 2]) + c.conversion * np.log(y[:, 0] / y[0, 0])
        d["log_identity_abs_error"] = float(np.max(abs(inv)))
    return d
