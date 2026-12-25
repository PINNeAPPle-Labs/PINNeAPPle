"""Academic causal second-kind Volterra reference for the constant kernel.

u(x) = f(x) + lam * integral_0^x u(s) ds, x in [0,L].
At amplitude=exponent=lam=1, perturbation=0, L=1 the legacy f=1,
u=exp(x) case is exactly recovered. A delayed continuous ramp forcing
allows a direct causality test. No physical geometry or domain units.
"""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import cumulative_simpson


@dataclass(frozen=True)
class VolterraConfig:
    length: float = 1.0
    amplitude: float = 1.0
    exponent: float = 1.0
    lam: float = 1.0
    perturbation: float = 0.0
    panels: int = 128

    def __post_init__(self):
        if not (
            0.8 <= self.length <= 1.2
            and 0.6 <= self.amplitude <= 1.5
            and 0.4 <= self.exponent <= 1.6
            and -2 <= self.lam <= 2
            and -0.25 <= self.perturbation <= 0.25
            and isinstance(self.panels, int)
            and 4 <= self.panels <= 4096
            and self.panels % 2 == 0
        ):
            raise ValueError("Outside the declared mathematical Volterra benchmark")


def source(c, x):
    x = np.asarray(x, dtype=float)
    return c.amplitude * (
        np.exp(c.exponent * x) - c.lam / c.exponent * np.expm1(c.exponent * x)
    ) + c.perturbation * np.maximum(x - c.length / 2, 0)


def exact(c, x):
    x = np.asarray(x, dtype=float)
    t = np.maximum(x - c.length / 2, 0)
    response = t if c.lam == 0 else np.expm1(c.lam * t) / c.lam
    return c.amplitude * np.exp(c.exponent * x) + c.perturbation * response


def solve(c):
    """Causal composite trapezoid Nyström march; no exact solution used."""
    nodes = np.linspace(0, c.length, c.panels + 1)
    h = c.length / c.panels
    forcing = source(c, nodes)
    denominator = 1 - c.lam * h / 2
    if denominator <= 0:
        raise ValueError("Singular or nonpositive local quadrature pivot")
    u = np.empty_like(nodes)
    integral = np.zeros_like(nodes)
    u[0] = forcing[0]
    for i in range(1, len(nodes)):
        u[i] = (forcing[i] + c.lam * (integral[i - 1] + h * u[i - 1] / 2)) / denominator
        integral[i] = integral[i - 1] + h * (u[i - 1] + u[i]) / 2
    if not np.all(np.isfinite(u)):
        raise ValueError("Nonfinite native solution")
    query = np.linspace(0, c.length, 129)
    field = np.interp(query, nodes, u)
    return dict(
        nodes=nodes,
        forcing=forcing,
        nodal_solution=u,
        prefix_integral=integral,
        query=query,
        field=field,
    )


def audit(c, r):
    nodes = np.linspace(0, c.length, c.panels + 1)
    query = np.linspace(0, c.length, 129)
    f = source(c, nodes)
    for key, expected in (("nodes", nodes), ("forcing", f), ("query", query)):
        if not np.array_equal(r[key], expected):
            raise ValueError(f"Archived Volterra {key} mismatch")
    u = r["nodal_solution"]
    if u.shape != nodes.shape or not np.all(np.isfinite(u)):
        raise ValueError("Invalid archived nodal solution")
    i = r["prefix_integral"]
    if i.shape != nodes.shape or not np.all(np.isfinite(i)):
        raise ValueError("Invalid archived integral")
    if not np.array_equal(r["field"], np.interp(query, nodes, u)):
        raise ValueError("Archived Volterra interpolation mismatch")
    scale = max(np.linalg.norm(u), 1e-30)
    # Reconstruct ledger using a vectorized independent panel integral.
    panel = np.diff(nodes) * (u[1:] + u[:-1]) / 2
    rebuilt = np.r_[0.0, np.cumsum(panel)]
    ref = exact(c, query)
    qfield = r["field"]
    qscale = max(np.linalg.norm(ref), 1e-30)
    # Independent higher-order prefix integration from reconstructed query,
    # not the marching integral. For nonmatching nodes this includes
    # interpolation error and is reported as such.
    high = cumulative_simpson(qfield, x=query, initial=0)
    residual = qfield - source(c, query) - c.lam * high
    return {
        "native_residual_relative": float(np.linalg.norm(u - f - c.lam * rebuilt) / scale),
        "prefix_ledger_relative": float(
            np.linalg.norm(i - rebuilt) / max(np.linalg.norm(rebuilt), 1e-30)
        ),
        "independent_simpson_relative": float(np.linalg.norm(residual) / qscale),
        "exact_relative_l2": float(np.linalg.norm(qfield - ref) / qscale),
        "exact_max_absolute": float(np.max(abs(qfield - ref))),
        "initial_value_error": float(abs(u[0] - c.amplitude)),
        "minimum_local_pivot": float(1 - c.lam * c.length / (2 * c.panels)),
    }


def learned_residual(c, query, predicted):
    """Strictly causal integral at every query: only previous and current nodes.

    Composite trapezoid is used here to avoid cumulative Simpson's odd-node
    dependence on a future neighboring sample. Independent analytic reference
    and Simpson native residual are separate checks.
    """
    x = np.asarray(query)
    u = np.asarray(predicted)
    if (
        x.shape != (129,)
        or u.shape != (129,)
        or not np.all(np.isfinite(u))
        or not np.allclose(x, np.linspace(0, c.length, 129), atol=1e-8, rtol=1e-6)
    ):
        raise ValueError("Complete finite native causal query required")
    i = np.r_[0.0, np.cumsum(np.diff(x) * (u[:-1] + u[1:]) / 2)]
    f = source(c, x)
    return dict(
        causal_integral_residual=float(
            np.linalg.norm(u - f - c.lam * i) / max(np.linalg.norm(u), 1e-30)
        ),
        initial_value_relative=float(abs(u[0] - c.amplitude) / c.amplitude),
    )
