"""Experimental scalar ODE tools. Coordinate order is (state, parameter)."""
from dataclasses import dataclass
from math import isfinite

import numpy as np
import sympy as sp


@dataclass(frozen=True)
class Equilibrium:
    state: sp.Expr
    multiplicity: int
    stability: str


def equilibria(rhs, x, mu, value):
    """All distinct real roots for a polynomial with exact rational coefficients."""
    if rhs.subs(mu, value).has(sp.Float):
        raise ValueError("use exact rational coefficients and parameter values")
    poly = sp.Poly(rhs.subs(mu, value), x, domain=sp.QQ)
    if poly.is_zero:
        raise ValueError("every state is an equilibrium")
    results = []
    for root, count in poly.real_roots(multiple=False):
        slope = poly.diff().eval(root)
        stability = "nonhyperbolic"
        if count == 1:
            stability = "stable" if slope < 0 else "unstable"
        results.append(Equilibrium(root, count, stability))
    return results


def scalar_candidate(rhs, x, mu, state, parameter):
    """Local derivative tests at an exact smooth equilibrium.

    Transcritical and pitchfork tests require a persistent constant branch.
    Shift a known branch to zero first. Degenerate cases stay unclassified.
    """
    point = {x: state, mu: parameter}

    def at(*variables):
        expr = rhs.diff(*variables) if variables else rhs
        result = sp.simplify(expr.subs(point))
        if result.is_real is not True or result.is_finite is not True or result.is_zero is None:
            raise ValueError("expected finite real derivatives with decidable zeros")
        return result

    if not at().is_zero or not at(x).is_zero:
        return "regular_or_off_branch"
    if not at(mu).is_zero and not at(x, x).is_zero:
        return "saddle_node"
    if sp.simplify(rhs.subs(x, state)) != 0 or at(x, mu).is_zero:
        return "unclassified"
    if not at(x, x).is_zero:
        return "transcritical"
    cubic = at(x, x, x)
    if cubic.is_negative:
        return "supercritical_pitchfork"
    if cubic.is_positive:
        return "subcritical_pitchfork"
    return "unclassified"


def continue_branch(rhs, x, mu, start, *, step, steps, direction=1, tol=1e-10):
    """Fixed-step pseudo-arclength continuation through regular scalar folds.

    The initial tangent is direction * (f_mu, -f_x) normalized. Correct
    each predictor in its normal plane. Reduce step on Newton failure.
    Branch switching at singular gradients is unsupported.
    """
    if (not isfinite(step) or step <= 0 or not isinstance(steps, int) or steps < 1
            or direction not in (-1, 1) or not isfinite(tol) or tol <= 0):
        raise ValueError("invalid continuation settings")
    evaluate = sp.lambdify((x, mu), (rhs, rhs.diff(x), rhs.diff(mu)), "numpy")

    def sample(z):
        values = np.asarray(evaluate(*z), dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("nonfinite residual or gradient")
        return values[0], values[1:]

    z = np.asarray(start, dtype=float)
    if z.shape != (2,) or not np.isfinite(z).all() or abs(sample(z)[0]) > tol:
        raise ValueError("start must be a finite equilibrium pair")
    points = [z]
    previous = None
    for _ in range(steps):
        _, grad = sample(z)
        norm = np.hypot(*grad)
        if norm <= tol:
            raise ValueError("singular branch tangent")
        tangent = direction * np.array([grad[1], -grad[0]]) / norm
        if previous is not None and tangent @ previous < 0:
            tangent *= -1
        predictor = z + step * tangent
        z = predictor.copy()
        for _ in range(20):
            f, grad = sample(z)
            residual = np.array([f, tangent @ (z - predictor)])
            if np.max(np.abs(residual)) <= tol:
                break
            z -= np.linalg.solve(np.vstack((grad, tangent)), residual)
        else:
            raise RuntimeError("Newton correction failed; reduce step")
        if not np.isfinite(z).all() or np.linalg.norm(z - predictor) > step:
            raise RuntimeError("unreliable correction; reduce step")
        points.append(z)
        previous = tangent
    return np.array(points)


def planar_hopf_candidate(jacobian, mu, value):
    """Test imaginary pair and transversal crossing along a planar branch.

    Pass the real 2x2 Jacobian already evaluated along equilibria as a
    function of mu. Nonlinear cycle existence and stability remain untested.
    """
    matrix = sp.Matrix(jacobian)
    if matrix.shape != (2, 2):
        raise ValueError("expected planar Jacobian")
    trace = matrix.trace()
    at = matrix.subs(mu, value)
    slope = sp.simplify(trace.diff(mu).subs(mu, value))
    if any(v.is_real is not True or v.is_finite is not True for v in [*at, slope]):
        raise ValueError("expected real finite Jacobian and trace derivative")
    return (sp.simplify(at.trace()).is_zero is True
            and sp.simplify(at.det()).is_positive is True and slope.is_zero is False)
