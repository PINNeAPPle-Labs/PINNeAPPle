"""The paper's own example on the square, with its manufactured solution and its source derived symbolically.

Paper: arXiv:2611.33549, Appendix A (eqs. 102-104) and Table 6, row "cubic": ``-Delta u + u^3 = F`` on the unit
square with the mixed partition ``M_sq`` (Dirichlet data on ``x in {0, 1}``, Neumann data on ``y in {0, 1}``) and
the manufactured solution ``S`` of eq. (102) in the scaled coordinates ``(xt, yt) = (2x - 1, 2y - 1)``.

The source is not retyped: it is differentiated from ``S`` with SymPy, so the residual of the exact solution is
zero to the arithmetic of the differentiation, and ``F``, the Dirichlet data and the flux come from one object.
"""
from __future__ import annotations

import numpy as np
import sympy as sp

from .global_relation import SquareCase

__all__ = ["manufactured_S", "manufactured_S3", "square_cubic", "square_exponential", "SQUARE_CASES"]

_COEFFICIENTS = (0.25, 0.2, -0.1, 0.12, 0.08, 0.07, 0.025, 0.015)


def _exp(u):
    """``exp`` that stays in whichever backend the caller uses (NumPy arrays or torch tensors)."""
    if hasattr(u, "detach"):
        import torch
        return torch.exp(u)
    return np.exp(u)


def _manufactured_S():
    """``S`` of eq. (102) and its two derivatives, in the scaled square coordinates."""
    xt, yt = sp.symbols("xt yt", real=True)
    basis = (sp.Integer(1), xt, yt, sp.sin(2 * xt) * sp.cos(yt) * sp.exp(sp.Rational(3, 10) * yt),
             sp.cos(3 * yt) * sp.sin(xt), sp.exp(sp.Rational(1, 2) * xt) * sp.cos(2 * yt),
             sp.sin(4 * xt + yt), sp.cos(xt - 3 * yt))
    S = sum(sp.Float(c) * b for c, b in zip(_COEFFICIENTS, basis, strict=True))
    return xt, yt, S


def manufactured_S(x, y):
    """``S`` of eq. (102) at physical coordinates of the unit square (``xt = 2x - 1``, ``yt = 2y - 1``)."""
    xt, yt, S = _SYMBOLIC
    return _lambda_S(2.0 * np.asarray(x) - 1.0, 2.0 * np.asarray(y) - 1.0)


_SYMBOLIC = _manufactured_S()
_lambda_S = sp.lambdify((_SYMBOLIC[0], _SYMBOLIC[1]), _SYMBOLIC[2], "numpy")


def manufactured_S3(x1, x2, x3):
    """``S3`` of eq. (105), the manufactured solution of the three-dimensional ball problem."""
    v = np.stack(np.broadcast_arrays(*(np.asarray(a, dtype=np.float64) for a in (x1, x2, x3))), axis=-1)
    a, b, c = v[..., 0], v[..., 1], v[..., 2]
    return (0.25 + 0.2 * a - 0.1 * b + 0.15 * c
            + 0.12 * np.sin(2 * a) * np.cos(b) * np.exp(0.3 * c)
            + 0.08 * np.cos(3 * b) * np.sin(a) * c
            + 0.07 * np.exp(0.5 * a) * np.cos(2 * b) * np.sin(c)
            + 0.025 * np.sin(4 * a + b - c) + 0.015 * np.cos(a - 3 * b + 2 * c))


def _cubic_case() -> SquareCase:
    """``-Delta u + u^3 = F`` on ``(0, 1)^2`` with ``M_sq`` and ``u* = S`` (Table 6, row "cubic")."""
    xt, yt, S = _SYMBOLIC
    x, y = sp.symbols("x y", real=True)
    Sxy = S.subs({xt: 2 * x - 1, yt: 2 * y - 1})
    lap = sp.diff(Sxy, x, 2) + sp.diff(Sxy, y, 2)
    F = -lap + Sxy ** 3          # not simplified: SymPy's simplify on the cube of this sum costs minutes
    dS = sp.diff(Sxy, y)
    exact = sp.lambdify((x, y), Sxy, "numpy")
    source = sp.lambdify((x, y), F, "numpy")

    def neumann(t, side):
        """``d_n u*`` on ``y = 0`` (minus) and ``y = 1`` (plus)."""
        dy = sp.lambdify((x, y), dS, "numpy")
        value = dy(np.asarray(t), np.full_like(np.asarray(t, dtype=np.float64), side))
        return -value if side == 0.0 else value

    return SquareCase(
        name="square_cubic",
        source=source,
        reaction=lambda u: u ** 3,
        reaction_derivative=lambda u: 3.0 * u ** 2,
        reaction_second=lambda u: 6.0 * u,
        exact=exact,
        neumann=neumann,
        reference="arXiv:2611.33549 Table 6 (cubic, M_sq) and eq. (102); Table 1 row 3",



    )


def square_cubic() -> SquareCase:
    """The manufactured cubic-reaction problem on the square: the paper's elliptic example (Table 1, row 3)."""
    return _cubic_case()


def _exponential_case() -> SquareCase:
    """``-Delta u + e^u = F`` on ``(0, 1)^2`` with ``M_sq`` and ``u* = S`` (Table 1, row 5, and Table 6)."""
    xt, yt, S = _SYMBOLIC
    x, y = sp.symbols("x y", real=True)
    Sxy = S.subs({xt: 2 * x - 1, yt: 2 * y - 1})
    F = -(sp.diff(Sxy, x, 2) + sp.diff(Sxy, y, 2)) + sp.exp(Sxy)
    dS = sp.diff(Sxy, y)
    exact = sp.lambdify((x, y), Sxy, "numpy")
    source = sp.lambdify((x, y), F, "numpy")
    dy = sp.lambdify((x, y), dS, "numpy")

    def neumann(t, side):
        value = dy(np.asarray(t), np.full_like(np.asarray(t, dtype=np.float64), side))
        return -value if side == 0.0 else value

    return SquareCase(
        name="square_exponential",
        source=source,
        reaction=_exp,
        reaction_derivative=_exp,
        reaction_second=_exp,
        exact=exact,
        neumann=neumann,
        reference="arXiv:2611.33549 Table 6 (exponential) and Table 1 (row 'exponential'); eq. (102) for S",
    )


def square_exponential() -> SquareCase:
    """The manufactured exponential-reaction problem on the square (the paper's second square case)."""
    return _exponential_case()


SQUARE_CASES = {"square_cubic": square_cubic, "square_exponential": square_exponential}
