"""Pure dimensionless bounded weak-parameter scalar integration exercise.

No physical mapping, geodesic, light/ray trajectory, angle or operational quantity.
"""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import cumulative_simpson


@dataclass(frozen=True)
class IntegralConfig:
    length: float = 1.1
    alpha: float = 0.18
    amplitude: float = 0.8
    panels: int = 128

    def __post_init__(self):
        if (
            not np.isfinite([self.length, self.alpha, self.amplitude]).all()
            or not (
                0.6 <= self.length <= 1.5
                and 0 <= self.alpha <= 0.3
                and 0.4 <= self.amplitude <= 1.2
            )
            or self.alpha * self.length**2 > 0.7
            or not isinstance(self.panels, int)
            or not 4 <= self.panels <= 4096
        ):
            raise ValueError("Outside bounded abstract scalar integration scope")


def integrand(c, x):
    return c.amplitude / np.sqrt(1 + c.alpha * x * x)


def exact(c, x):
    if c.alpha == 0:
        return c.amplitude * x
    return c.amplitude * np.arcsinh(np.sqrt(c.alpha) * x) / np.sqrt(c.alpha)


def first_order(c, x):
    return c.amplitude * (x - c.alpha * x**3 / 6)


def remainder_bound(c, x):
    # Taylor theorem for (1+z)^(-1/2), z>=0: 0<=remainder<=3z^2/8.
    return 3 * c.amplitude * c.alpha**2 * x**5 / 40


def solve(c):
    x = np.linspace(0, c.length, c.panels + 1)
    dx = c.length / c.panels
    mids = (x[:-1] + x[1:]) / 2
    edges = integrand(c, x)
    middle = integrand(c, mids)
    increments = dx / 6 * (edges[:-1] + 4 * middle + edges[1:])
    cumulative = np.r_[0.0, np.cumsum(increments)]
    return {
        "x": x,
        "edge_values": edges,
        "mid_values": middle,
        "increments": increments,
        "integral": cumulative,
        "remainder": cumulative - first_order(c, x),
    }


def diagnostics(c, x, y):
    if (
        not np.array_equal(x, np.linspace(0, c.length, c.panels + 1))
        or y.shape != (len(x), 2)
        or not np.isfinite(y).all()
    ):
        raise ValueError("Complete finite mathematical interval required")
    integral_value, R = y.T
    ref = exact(c, x)
    bound = remainder_bound(c, x)
    scale = c.amplitude * c.length
    independent = cumulative_simpson(integrand(c, x), x=x, initial=0)
    return {
        "integral_relative_l2": float(np.linalg.norm(integral_value - ref) / np.linalg.norm(ref)),
        "independent_prefix_abs_scaled": float(np.max(abs(integral_value - independent)) / scale),
        "initial_abs_scaled": float(np.max(abs(y[0])) / scale),
        "increment_negative_scaled": max(0.0, float(-np.min(np.diff(integral_value))) / scale),
        "remainder_identity_scaled": float(np.max(abs(R - integral_value + first_order(c, x))) / scale),
        "remainder_lower_scaled": max(0.0, float(-R.min()) / scale),
        "remainder_upper_scaled": max(0.0, float(np.max(R - bound)) / scale),
        "remainder_rel_l2": float(
            np.linalg.norm(R - (ref - first_order(c, x)))
            / max(np.linalg.norm(ref - first_order(c, x)), 1e-12)
        ),
        "final_integral": float(integral_value[-1]),
        "final_remainder": float(R[-1]),
        "final_bound": float(bound[-1]),
    }


def audit(c, r):
    x = r["x"]
    dx = c.length / c.panels
    if not np.array_equal(r["edge_values"], integrand(c, x)) or not np.array_equal(
        r["mid_values"], integrand(c, (x[:-1] + x[1:]) / 2)
    ):
        raise ValueError("Archived quadrature sample mismatch")
    inc = dx / 6 * (r["edge_values"][:-1] + 4 * r["mid_values"] + r["edge_values"][1:])
    if not np.array_equal(r["increments"], inc) or not np.array_equal(
        r["integral"], np.r_[0.0, np.cumsum(inc)]
    ):
        raise ValueError("Archived quadrature recurrence mismatch")
    return diagnostics(c, x, np.column_stack((r["integral"], r["remainder"])))
