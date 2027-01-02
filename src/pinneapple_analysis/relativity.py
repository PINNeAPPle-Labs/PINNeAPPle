"""Symbolic Levi-Civita connection and Ricci tensor in a regular 4D chart.

Supply a symmetric Lorentzian metric in coordinate order. Signature and
chart domain are caller assumptions. Geometric units G=c=1, signature -+++.
"""
import sympy as sp


def schwarzschild(coords, mass):
    """Exterior Schwarzschild chart (r > 2M, 0 < theta < pi)."""
    _, r, theta, _ = coords
    lapse = 1 - 2 * mass / r
    return sp.diag(-lapse, 1 / lapse, r**2, r**2 * sp.sin(theta)**2)


def connection_ricci(metric, coords):
    """Return Gamma[a,b,c] and R[b,c] for the supplied covariant metric."""
    g = sp.Matrix(metric)
    if len(coords) != 4 or len(set(coords)) != 4 or g.shape != (4, 4) or g != g.T:
        raise ValueError("expected four distinct coordinates and symmetric 4x4 metric")
    inv = g.inv()
    indices = range(4)
    gamma = sp.MutableDenseNDimArray.zeros(4, 4, 4)
    for a in indices:
        for b in indices:
            for c in range(b, 4):
                term = sum(inv[a, d] * (
                    g[d, c].diff(coords[b]) + g[d, b].diff(coords[c])
                    - g[b, c].diff(coords[d])) for d in indices)
                gamma[a, b, c] = gamma[a, c, b] = sp.simplify(term / 2)

    def component(b, c):
        expr = sum(
            gamma[a, b, c].diff(coords[a]) - gamma[a, b, a].diff(coords[c])
            + sum(gamma[a, a, d] * gamma[d, b, c] - gamma[a, c, d] * gamma[d, b, a]
                  for d in indices)
            for a in indices
        )
        return sp.simplify(sp.trigsimp(sp.expand_trig(expr)))

    return gamma, sp.Matrix(4, 4, component)
