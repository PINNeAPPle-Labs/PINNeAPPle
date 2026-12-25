"""Pure mathematical normalized spherical NFW radial Poisson reference.

NFW density is singular as 1/r at the origin. Integrated shell source is
finite and no density is sampled at r=0. Potential is finite; the one-sided
radial derivative has a nonzero limit (vector gradient at the exact origin
is not defined). Radial finite volume on [0,R], boundary gauge from the
infinite-profile analytic potential; not a Cartesian solve or a physical
halo inference/navigation tool.
"""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad


@dataclass(frozen=True)
class NFWConfig:
    radius: float = 6.0
    rs: float = 1.0
    rho_s: float = 1.0
    G: float = 1.0
    cells: int = 128
    grading: float = 1.4

    def __post_init__(self):
        if not (
            2 <= self.radius <= 12
            and 0.5 <= self.rs <= 2
            and 0.5 <= self.rho_s <= 1.8
            and 0.7 <= self.G <= 1.3
            and isinstance(self.cells, int)
            and 8 <= self.cells <= 4096
            and 1 <= self.grading <= 2
        ):
            raise ValueError("Outside normalized mathematical radial NFW benchmark")


def mass_exact(c, r):
    x = np.asarray(r, dtype=float) / c.rs
    # Stable central series for log(1+x)-x/(1+x).
    y = np.log1p(x) - x / (1 + x)
    small = x < 1e-4
    y = np.where(small, sum((-1) ** k * (k - 1) / k * x**k for k in range(2, 9)), y)
    return 4 * np.pi * c.rho_s * c.rs**3 * y


def potential_exact(c, r):
    x = np.asarray(r, dtype=float) / c.rs
    ratio = np.divide(np.log1p(x), x, out=np.ones_like(x), where=x != 0)
    return -4 * np.pi * c.G * c.rho_s * c.rs**2 * ratio


def gradient_exact(c, r):
    r = np.asarray(r, dtype=float)
    central = 2 * np.pi * c.G * c.rho_s * c.rs
    return np.divide(c.G * mass_exact(c, r), r * r, out=np.full_like(r, central), where=r != 0)


def mass_integrand(c, r):
    # 4*pi*r²*rho(r), algebraically cancelled central cusp (including r=0).
    return 4 * np.pi * c.rho_s * c.rs * np.asarray(r) / (1 + np.asarray(r) / c.rs) ** 2


def quadrature_shell(c, a, b):
    z, w = np.polynomial.legendre.leggauss(4)
    a = np.asarray(a)
    b = np.asarray(b)
    r = (a[..., None] + b[..., None]) / 2 + (b - a)[..., None] * z / 2
    return (b - a) / 2 * np.sum(w * mass_integrand(c, r), axis=-1)


def axes(c):
    edges = c.radius * np.linspace(0, 1, c.cells + 1) ** c.grading
    return edges, (edges[:-1] + edges[1:]) / 2


def solve(c):
    edges, center = axes(c)
    shell = quadrature_shell(c, edges[:-1], edges[1:])
    enclosed = np.r_[0.0, np.cumsum(shell)]
    flux = c.G * enclosed
    # Conservative shell flux q=r² Phi'=G*M. Outer Dirichlet gauge from
    # analytic infinite NFW, not a finite mass gravitational truncation.
    boundary = float(potential_exact(c, c.radius))
    phi = np.empty(c.cells)
    phi[-1] = boundary - flux[-1] * (edges[-1] - center[-1]) / edges[-1] ** 2
    drop = flux[1:-1] * np.diff(center) / edges[1:-1] ** 2
    phi[:-1] = phi[-1] - np.cumsum(drop[::-1])[::-1]
    m = center * 0 + enclosed[:-1] + quadrature_shell(c, edges[:-1], center)
    grad = c.G * m / center**2
    # One-sided radial derivative central limit; vector direction undefined.
    central_grad = 2 * np.pi * c.G * c.rho_s * c.rs
    central_phi = float(phi[0] - central_grad * center[0])
    return dict(
        edges=edges,
        center=center,
        shell_mass=shell,
        enclosed_face=enclosed,
        flux=flux,
        potential=phi,
        enclosed_center=m,
        radial_gradient=grad,
        outer_potential=np.array(boundary),
        central_potential=np.array(central_phi),
        central_radial_gradient=np.array(central_grad),
    )


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def audit(c, r):
    edges, center = axes(c)
    if not np.array_equal(r["edges"], edges) or not np.array_equal(r["center"], center):
        raise ValueError("Archived radial mesh mismatch")
    shell = r["shell_mass"]
    enclosed = r["enclosed_face"]
    q = r["flux"]
    phi = r["potential"]
    mc = r["enclosed_center"]
    g = r["radial_gradient"]
    if (
        shell.shape != (c.cells,)
        or enclosed.shape != (c.cells + 1,)
        or q.shape != enclosed.shape
        or any(a.shape != (c.cells,) for a in (phi, mc, g))
        or not all(np.all(np.isfinite(a)) for a in (shell, enclosed, q, phi, mc, g))
        or np.any(shell <= 0)
        or np.any(mc <= 0)
        or enclosed[0] != 0
        or q[0] != 0
    ):
        raise ValueError("Invalid native spherical source/field")
    boundary = float(potential_exact(c, c.radius))
    if float(r["outer_potential"]) != boundary:
        raise ValueError("Outer gauge mismatch")
    # Independent analytic shell source, local FV balances and energy identity.
    ref_shell = np.diff(mass_exact(c, edges))
    face_grad = np.r_[
        np.diff(phi) / np.diff(center), (boundary - phi[-1]) / (edges[-1] - center[-1])
    ]
    q_from_phi = edges[1:] ** 2 * face_grad
    drops = np.r_[np.diff(phi), boundary - phi[-1]]
    lengths = np.r_[np.diff(center), edges[-1] - center[-1]]
    energy = float(np.sum(edges[1:] ** 2 * drops * drops / lengths))
    source_work = float(-np.dot(c.G * shell, phi - boundary))
    adaptive_mass = quad(
        lambda x: float(mass_integrand(c, x)), 0, c.radius, epsabs=1e-11, epsrel=1e-12
    )[0]
    central = float(phi[0] - 2 * np.pi * c.G * c.rho_s * c.rs * center[0])
    if (
        central != float(r["central_potential"])
        or float(r["central_radial_gradient"]) != 2 * np.pi * c.G * c.rho_s * c.rs
    ):
        raise ValueError("Central radial limit mismatch")
    return {
        "shell_mass_relative": rel(shell, ref_shell),
        "face_mass_integral_relative": rel(enclosed[1:], mass_exact(c, edges[1:])),
        "independent_total_mass_relative": abs(float(enclosed[-1]) - adaptive_mass) / adaptive_mass,
        "local_flux_relative": float(
            np.sum(abs(np.diff(q) - c.G * shell)) / max(abs(q[-1]), 1e-30)
        ),
        "flux_mass_relative": rel(q, c.G * enclosed),
        "potential_flux_relative": rel(q_from_phi, q[1:]),
        "energy_identity_relative": abs(energy - source_work)
        / max(abs(energy), abs(source_work), 1e-30),
        "energy": energy,
        "source_work": source_work,
        "potential_exact_relative_l2": rel(phi, potential_exact(c, center)),
        "mass_exact_relative_l2": rel(mc, mass_exact(c, center)),
        "gradient_exact_relative_l2": rel(g, gradient_exact(c, center)),
        "gradient_mass_identity_relative": rel(g, c.G * mc / center**2),
        "central_potential_relative": abs(central - float(potential_exact(c, 0)))
        / abs(float(potential_exact(c, 0))),
        "center_limit_radial_derivative": float(r["central_radial_gradient"]),
        "potential_monotone_violation": float(max(0.0, -np.min(np.diff(phi)))),
        "enclosed_mass_monotone_violation": float(max(0.0, -np.min(np.diff(mc)))),
        "outer_mass": float(enclosed[-1]),
        "central_potential": central,
    }


def learned_diagnostics(c, x, pred):
    x = np.asarray(x)
    p = np.asarray(pred)
    edges, center = axes(c)
    if (
        x.shape != (c.cells,)
        or p.shape != (c.cells, 3)
        or not np.all(np.isfinite(p))
        or not np.allclose(x, center, rtol=1e-6, atol=1e-8)
    ):
        raise ValueError("Full finite radial cell-centre query required")
    phi, m, g = p.T
    # Unmodified field labels; integral and exact physical source tests.
    # Cell-centred gradient is independently compared to numerical
    # differentiation away from endpoints (not exact face flux).
    numerical = np.gradient(phi, center, edge_order=2)
    return {
        "potential_sign_violation": float(max(0.0, np.max(phi))),
        "mass_nonnegative_violation": float(max(0.0, -np.min(m))),
        "mass_monotone_violation": float(
            max(0.0, -np.min(np.diff(m))) / max(np.max(abs(m)), 1e-30)
        ),
        "potential_monotone_violation": float(
            max(0.0, -np.min(np.diff(phi))) / max(np.max(abs(phi)), 1e-30)
        ),
        "gradient_mass_identity_relative": rel(g, c.G * m / center**2),
        "gradient_potential_relative": rel(g[1:-1], numerical[1:-1]),
        "source_mass_relative": rel(m, mass_exact(c, center)),
    }
