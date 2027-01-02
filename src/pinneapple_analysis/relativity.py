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


def kerr(coords, mass, spin):
    """Boyer-Lindquist exterior metric. spin is a=J/M, in length units."""
    _, r, theta, _ = coords
    sigma = r**2 + spin**2 * sp.cos(theta)**2
    delta = r**2 - 2 * mass * r + spin**2
    s = sp.sin(theta)**2
    f = 2 * mass * r / sigma
    metric = sp.diag(f - 1, sigma / delta, sigma, (r**2 + spin**2 + f * spin**2 * s) * s)
    metric[0, 3] = metric[3, 0] = -spin * f * s
    return metric


def curvature(metric, coords):
    """Return R^a_bcd, covariant Einstein tensor and Kretschmann scalar.

    Intended for small symbolic expressions. Zero scalar alone does not
    imply flatness (e.g. vacuum plane waves).
    """
    from itertools import product

    g = sp.Matrix(metric)
    gamma, ricci = connection_ricci(g, coords)
    inv = g.inv()
    idx = range(4)
    tensor = sp.MutableDenseNDimArray.zeros(4, 4, 4, 4)
    for a, b, c in product(idx, repeat=3):
        for d in range(c + 1, 4):
            term = (gamma[a, d, b].diff(coords[c]) - gamma[a, c, b].diff(coords[d])
                    + sum(gamma[a, c, e] * gamma[e, d, b] - gamma[a, d, e] * gamma[e, c, b]
                          for e in idx))
            tensor[a, b, c, d] = sp.simplify(sp.expand_trig(term))
            tensor[a, b, d, c] = -tensor[a, b, c, d]
    # Contract R^a_bcd with R_a^bcd, one index at a time.
    keys = list(product(idx, repeat=4))
    dual = {key: tensor[key] for key in keys}
    for axis, matrix in enumerate((g, inv, inv, inv)):
        dual = {key: sum(matrix[key[axis], j] * dual[key[:axis] + (j,) + key[axis+1:]]
                         for j in idx if matrix[key[axis], j] != 0) for key in keys}
    scalar = sp.simplify(sum(tensor[key] * dual[key] for key in keys))
    einstein = (ricci - g * (inv * ricci).trace() / 2).applyfunc(sp.simplify)
    return tensor, einstein, scalar


def geodesic(metric, coords, position, velocity, affine, *, kind, domain=None,
             rtol=1e-10, atol=1e-12):
    """Integrate with fixed metric parameters. Return (positions, velocities, norms).

    Use proper time for timelike paths and an affine parameter for light.
    Pass domain(position) to reject stages outside a regular chart. Monitor
    returned g(v,v) for drift. Only supply trusted symbolic expressions.
    """
    import numpy as np
    from scipy.integrate import solve_ivp

    g = sp.Matrix(metric)
    if (g.shape != (4, 4) or g != g.T or len(coords) != 4 or len(set(coords)) != 4
            or g.free_symbols.difference(coords)):
        raise ValueError("expected symmetric 4D metric with fixed parameters")
    t, q, v = [np.asarray(z, dtype=float) for z in (affine, position, velocity)]
    if (q.shape != (4,) or v.shape != (4,) or t.ndim != 1 or t.size < 2
            or not np.all(np.diff(t) > 0) or not np.isfinite(np.r_[t, q, v]).all()
            or not np.any(v) or kind not in ("null", "timelike")):
        raise ValueError("invalid geodesic initial data or affine samples")
    evaluate = sp.lambdify(coords, [g] + [g.diff(x) for x in coords], "numpy")

    def geometry(point):
        if domain is not None and not domain(point):
            raise ValueError("outside chart domain")
        data = np.asarray(evaluate(*point), dtype=float)
        if not np.isfinite(data).all():
            raise ValueError("nonfinite metric or derivatives")
        return data[0], data[1:]

    initial, _ = geometry(q)
    eig = np.linalg.eigvalsh(initial)
    if not eig[0] < 0 < eig[1]:
        raise ValueError("expected Lorentzian signature -+++")
    target = 0 if kind == "null" else -1
    check = v / np.max(np.abs(v)) if kind == "null" else v
    if not np.isclose(check @ initial @ check, target, rtol=0, atol=1e-9):
        raise ValueError("velocity does not satisfy requested normalization")

    def rhs(_, state):
        metric_at, dg = geometry(state[:4])
        u = state[4:]
        # Lowered Christoffel contraction via Euler-Lagrange equations.
        force = 0.5 * (dg @ u @ u) - np.einsum("ijk,i,k->j", dg, u, u)
        return np.r_[u, np.linalg.solve(metric_at, force)]

    solution = solve_ivp(rhs, (t[0], t[-1]), np.r_[q, v], t_eval=t,
                         method="DOP853", rtol=rtol, atol=atol)
    if not solution.success:
        raise RuntimeError(solution.message)
    points, speeds = solution.y[:4].T, solution.y[4:].T
    norms = np.array([u @ geometry(p)[0] @ u for p, u in zip(points, speeds)])
    return points, speeds, norms


def tidal_strength(metric, coords, tensor, positions, velocities):
    """Largest absolute tidal eigenvalue along a unit timelike path.

    Use R^a_bcd from curvature with the same chart and fixed parameters.
    This observer-dependent diagnostic has units of inverse length squared.
    """
    import numpy as np

    p, v = (np.asarray(z, dtype=float) for z in (positions, velocities))
    if (p.ndim != 2 or p.shape[1] != 4 or len(p) == 0 or p.shape != v.shape
            or not np.isfinite(p).all() or not np.isfinite(v).all()):
        raise ValueError("expected matching finite (N,4) arrays")
    u = sp.symbols("u0:4", cls=sp.Dummy)
    tidal = sp.Matrix(4, 4, lambda i, j: sum(tensor[i, b, j, d] * u[b] * u[d]
                                           for b in range(4) for d in range(4)))
    evaluate = sp.lambdify((*coords, *u), (metric, tidal), "numpy")
    strengths = []
    for point, speed in zip(p, v):
        g, operator = evaluate(*point, *speed)
        if not np.isclose(speed @ g @ speed, -1, atol=1e-7, rtol=0):
            raise ValueError("expected unit timelike observer")
        strengths.append(np.max(np.abs(np.linalg.eigvals(operator))))
    return np.asarray(strengths)
