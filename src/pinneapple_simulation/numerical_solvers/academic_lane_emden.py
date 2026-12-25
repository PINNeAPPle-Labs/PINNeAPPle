"""Dimensionless mathematical Lane–Emden polytropic ODE reference.

Regular centre theta(0)=1, theta'(0)=0. We march theta and the integral
m=-xi² theta' by centre-subtracted RK4, initialize the regular series through sixth
order, and terminate at the first positive root (if in the domain).
No dimensional stellar or engineering calculations.
"""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import cumulative_simpson, solve_ivp
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import brentq


@dataclass(frozen=True)
class LaneEmdenConfig:
    radius: float = 2.0
    n: float = 1.0
    panels: int = 256

    def __post_init__(self):
        if not (
            0.5 <= self.radius <= 16
            and 0 <= self.n <= 5
            and isinstance(self.panels, int)
            and 32 <= self.panels <= 16384
            and self.radius / self.panels <= 0.125
        ):
            raise ValueError("Outside declared dimensionless Lane–Emden domain")


def series(x, n):
    """Regular even series and integral through theta order xi^6."""
    a = n * (8 * n - 5)
    theta = 1 - x * x / 6 + n * x**4 / 120 - a * x**6 / 15120
    m = x**3 / 3 - n * x**5 / 30 + a * x**7 / 2520
    return np.array([theta, m])


def density(theta, n):
    # A real-power extension only to bracket a zero; no values beyond
    # the first root are returned, used as labels, or represented as density.
    return 1.0 if n == 0 else max(theta, 0.0) ** n


def rhs(x, u, n):
    return np.array([-u[1] / (x * x), x * x * density(u[0], n)])


def leading(x):
    return np.array([1 - x * x / 6, x**3 / 3])


def correction_rhs(x, z, n):
    # Analytically subtract the leading centre behaviour to remove the
    # artificial order reduction in RK stages containing m/x**2.
    theta = leading(x)[0] + z[0]
    return np.array([-z[1] / (x * x), x * x * (density(theta, n) - 1)])


def theta_phi(x, u):
    x = np.asarray(x)
    u = np.asarray(u)
    phi = np.divide(-u[:, 1], x * x, out=np.zeros(len(x)), where=x > 0)
    return np.column_stack((u[:, 0], phi, u[:, 1]))


def solve(c):
    h = c.radius / c.panels
    x = [0.0, h]
    u = [np.array([1.0, 0.0]), series(h, c.n)]
    root = False
    for k in range(1, c.panels):
        r = k * h
        a = u[-1]
        z = a - leading(r)
        k1 = correction_rhs(r, z, c.n)
        k2 = correction_rhs(r + h / 2, z + h * k1 / 2, c.n)
        k3 = correction_rhs(r + h / 2, z + h * k2 / 2, c.n)
        k4 = correction_rhs(r + h, z + h * k3, c.n)
        b = leading(r + h) + z + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        if b[0] <= 0:
            spline = CubicHermiteSpline(
                [r, r + h], np.stack((a, b)), np.stack((rhs(r, a, c.n), rhs(r + h, b, c.n))), axis=0
            )
            event = brentq(lambda z, spline=spline: float(spline(z)[0]), r, r + h, xtol=1e-14)
            value = spline(event)
            value[0] = 0.0
            x.append(event)
            u.append(value)
            root = True
            break
        x.append((k + 1) * h)
        u.append(b)
    x = np.asarray(x)
    u = np.asarray(u)
    if not np.all(np.isfinite(u)) or np.any(u[:, 0] < 0) or np.any(np.diff(u[:, 1]) < 0):
        raise ValueError("Nonphysical mathematical interior")
    # Derivative from integral identity, no evaluation beyond the event.
    deriv = np.array([rhs(r, y, c.n) if r > 0 else [0.0, 0.0] for r, y in zip(x, u, strict=True)])
    interp = CubicHermiteSpline(x, u, deriv, axis=0)
    query = np.linspace(0, x[-1], 129)
    qstate = interp(query)
    if root:
        qstate[-1, 0] = 0
    return dict(
        nodes=x,
        state=u,
        node_derivative=deriv,
        query=query,
        field=theta_phi(query, qstate),
        first_zero=np.array(root),
    )


def independent(c, query):
    """Independent adaptive DOP853 in theta/phi variables, true root event."""
    eps = min(1e-5, c.radius / 10000)
    y0 = np.array([1 - eps**2 / 6, -eps / 3])

    def f(x, y):
        return [y[1], -2 * y[1] / x - density(y[0], c.n)]

    def event(x, y):
        return y[0]

    event.terminal = True
    event.direction = -1
    r = solve_ivp(
        f,
        (eps, c.radius),
        y0,
        method="DOP853",
        rtol=2e-12,
        atol=2e-14,
        events=event,
        dense_output=True,
        max_step=0.08,
    )
    if not r.success:
        raise ValueError("Independent ODE failed")
    # Near numerical event disagreement, compare only the common interior.
    xx = np.asarray(query)
    xx = np.minimum(xx, r.t[-1])
    z = r.sol(np.maximum(xx, eps)).T
    z[xx < eps] = np.column_stack((1 - xx[xx < eps] ** 2 / 6, -xx[xx < eps] / 3))
    return (
        np.column_stack((z[:, 0], z[:, 1], -xx * xx * z[:, 1])),
        bool(len(r.t_events[0])),
        float(r.t[-1]),
    )


def exact(n, x):
    x = np.asarray(x)
    if n == 0:
        theta = 1 - x * x / 6
        phi = -x / 3
    elif n == 1:
        theta = np.sinc(x / np.pi)
        phi = np.divide(x * np.cos(x) - np.sin(x), x * x, out=np.zeros_like(x), where=x != 0)
    elif n == 5:
        theta = (1 + x * x / 3) ** (-0.5)
        phi = -x / 3 * (1 + x * x / 3) ** (-1.5)
    else:
        raise ValueError("Closed-form only for n=0,1,5")
    return np.column_stack((theta, phi, -x * x * phi))


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def audit(c, r):
    x = r["nodes"]
    u = r["state"]
    q = r["query"]
    f = r["field"]
    root = bool(r["first_zero"])
    if (
        u.shape != (len(x), 2)
        or not np.all(np.isfinite(u))
        or x[0] != 0
        or not np.all(np.diff(x) > 0)
        or not np.array_equal(q, np.linspace(0, x[-1], 129))
        or not np.array_equal(u[0], [1.0, 0.0])
        or x[-1] > c.radius + 1e-12
        or (root and u[-1, 0] != 0)
        or (not root and abs(x[-1] - c.radius) > 1e-12)
        or np.min(u[:, 0]) < 0
        or np.any(np.diff(u[:, 1]) < -1e-12)
    ):
        raise ValueError("Invalid native Lane–Emden archive")
    d = np.array([rhs(z, y, c.n) if z > 0 else [0.0, 0.0] for z, y in zip(x, u, strict=True)])
    if not np.array_equal(d, r["node_derivative"]):
        raise ValueError("Native derivative mismatch")
    v = CubicHermiteSpline(x, u, d, axis=0)(q)
    if root:
        v[-1, 0] = 0
    if not np.array_equal(theta_phi(q, v), f):
        raise ValueError("Native Hermite reconstruction mismatch")
    ref, ref_root, ref_end = independent(c, q)
    # Independent Simpson reconstruction from saved dense field (not RK stages).
    mass = cumulative_simpson(q * q * np.array([density(t, c.n) for t in f[:, 0]]), x=q, initial=0)
    theta = 1 + cumulative_simpson(f[:, 1], x=q, initial=0)
    e = {
        "adaptive_relative_l2": rel(f, ref),
        "independent_mass_relative": rel(f[:, 2], mass),
        "independent_theta_relative": rel(f[:, 0], theta),
        "center_error": float(np.max(abs(f[0] - [1, 0, 0]))),
        "first_zero_detected": root,
        "reference_first_zero_detected": ref_root,
        "first_zero_error": abs(x[-1] - ref_end) if root and ref_root else 0.0,
        "end": float(x[-1]),
        "min_theta": float(np.min(f[:, 0])),
        "max_theta_increase": float(max(0.0, np.max(np.diff(f[:, 0])))),
    }
    if c.n in (0, 1, 5):
        e["closed_form_relative_l2"] = rel(f, exact(c.n, q))
    return e


def learned_diagnostics(c, q, pred):
    q = np.asarray(q)
    f = np.asarray(pred)
    if (
        f.shape != (129, 3)
        or not np.all(np.isfinite(f))
        or q.shape != (129,)
        or not np.allclose(q, np.linspace(0, c.radius, 129), rtol=1e-6, atol=1e-8)
    ):
        raise ValueError("Full finite interior query required")
    # Negative fractional-power theta is invalid. Report bound violation and
    # use nonnegative extension for the residual only; never change prediction.
    density_pred = np.array([density(t, c.n) for t in f[:, 0]])
    return {
        "center_error": float(np.max(abs(f[0] - [1, 0, 0]))),
        "theta_bounds_violation": float(
            max(0.0, -float(np.min(f[:, 0])), float(np.max(f[:, 0])) - 1)
        ),
        "monotonic_theta_violation": float(max(0.0, np.max(np.diff(f[:, 0])))),
        "integral_mass_relative": rel(
            f[:, 2], cumulative_simpson(q * q * density_pred, x=q, initial=0)
        ),
        "theta_integral_relative": rel(f[:, 0], 1 + cumulative_simpson(f[:, 1], x=q, initial=0)),
        "mass_derivative_identity_relative": rel(f[:, 2], -q * q * f[:, 1]),
    }
