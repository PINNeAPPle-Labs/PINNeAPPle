"""Steady dimensionless mathematical thin accretion-disc radial quadrature.

Canonical zero-inner-flux SS73 plus synthetic nonnegative inner-boundary
lift and source scale. No physical disk calibration, vertical structure,
dynamics, motion, actual equipment, or operational design.
"""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.integrate import trapezoid


@dataclass(frozen=True)
class DiskConfig:
    outer: float = 12.0
    source_scale: float = 1.0
    inner_flux: float = 0.0
    n: int = 128

    def __post_init__(self):
        if (
            not np.isfinite(list(asdict(self).values())).all()
            or not 2 <= self.outer <= 1e4
            or self.source_scale <= 0
            or not 0 <= self.inner_flux <= 0.1
            or not isinstance(self.n, int)
            or self.n < 8
        ):
            raise ValueError("Invalid dimensionless radial domain or boundary data")


def axes(c):
    return np.linspace(0, np.log(c.outer), c.n + 1)


def exact(c, r):
    return (c.inner_flux + c.source_scale * (1 - r ** (-0.5))) / r**3


def luminosity_exact(c):
    R = c.outer
    return (c.inner_flux + c.source_scale) * (1 - 1 / R) - (2 * c.source_scale / 3) * (
        1 - R ** (-1.5)
    )


def solve(c):
    s = axes(c)
    r = np.exp(s)
    ds = np.diff(s)
    # Midpoint finite-volume source integration in log radius.
    dq = 0.5 * c.source_scale * np.exp(-0.5 * (s[1:] + s[:-1]) / 2) * ds
    h = np.r_[c.inner_flux, c.inner_flux + np.cumsum(dq)]
    f = h / r**3
    t = f**0.25
    return dict(
        log_radius=s, radius=r, source_increment=dq, transformed_flux=h, flux=f, temperature=t
    )


def diagnostics(c, f, t):
    s = axes(c)
    r = np.exp(s)
    if (
        f.shape != r.shape
        or t.shape != r.shape
        or not np.isfinite(f).all()
        or not np.isfinite(t).all()
    ):
        raise ValueError("Invalid complete normalized radial fields")
    exact_f = exact(c, r)
    exact_t = exact_f**0.25
    h = r**3 * f
    dq = 0.5 * c.source_scale * np.exp(-0.5 * (s[1:] + s[:-1]) / 2) * np.diff(s)
    source_exact = c.source_scale * (1 - c.outer ** (-0.5))
    scale = max(source_exact, c.inner_flux, 1e-12)
    # Independent analytic cumulative source and exact integral; numerical
    # closure is measured against the specified midpoint source rule.
    lum = float(trapezoid(r**2 * f, s))
    lum_exact = luminosity_exact(c)
    flux_scale = max(float(exact_f.max()), 1e-12)
    temp_scale = max(float(exact_t.max()), 1e-12)
    return dict(
        flux_relative_l2=float(np.linalg.norm(f - exact_f) / np.linalg.norm(exact_f)),
        temperature_relative_l2=float(np.linalg.norm(t - exact_t) / np.linalg.norm(exact_t)),
        source_integral_relative=abs(float(dq.sum()) - source_exact) / scale,
        local_balance_relative=float(np.sum(abs(np.diff(h) - dq))) / scale,
        total_balance_relative=abs(float(h[-1] - h[0] - dq.sum())) / scale,
        inner_boundary_relative=abs(float(f[0]) - c.inner_flux) / flux_scale,
        thermal_identity_relative=float(np.max(abs(t**4 - f))) / flux_scale,
        negativity_relative=max(0.0, float(-f.min()) / flux_scale, float(-t.min()) / temp_scale),
        luminosity=lum,
        luminosity_exact=lum_exact,
        luminosity_relative=abs(lum - lum_exact) / lum_exact,
        peak_radius=float(r[np.argmax(f)]),
    )


def audit(c, r):
    s = axes(c)
    x = np.exp(s)
    dq = 0.5 * c.source_scale * np.exp(-0.5 * (s[1:] + s[:-1]) / 2) * np.diff(s)
    for k, v in (("log_radius", s), ("radius", x), ("source_increment", dq)):
        if not np.array_equal(r[k], v):
            raise ValueError("Native dimensionless domain/source mismatch")
    if not np.allclose(r["transformed_flux"], x**3 * r["flux"], rtol=1e-13, atol=1e-15):
        raise ValueError("Native transformed field mismatch")
    return diagnostics(c, r["flux"], r["temperature"])
