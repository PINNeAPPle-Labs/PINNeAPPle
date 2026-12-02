"""Your own problem on the same construction: a new mixed-boundary PDE, defined in a dozen lines.

The framework separates *the method* (the FokasNets lift + the Global Relation completion, in
:mod:`pinneapple_physics.fokasnets`) from *the problem* (a :class:`SquareCase`: a source, a reaction and, when you
have one, the exact solution and the real flux). Changing the problem means writing the second thing.

Here: steady conduction in a square plate, `-Delta u = 0` with the temperature fixed on the vertical sides and the
flux prescribed on the horizontal ones, and the exact solution `u* = cos(2x) cosh(2(y - 1/2))`, which is harmonic.
The trace the Global Relation completes is `u` on `y = 0, 1` (what a thermocouple would have to sit on an insulated
edge to measure) and the flux on `x = 0, 1`.

    python examples/reproductions/fokasnets_georgiou2026/custom_case.py --quasi-newton 3000
"""
from __future__ import annotations

import argparse

import numpy as np

from pinneapple_physics.fokasnets import SquareCase, SquareConstruction, SquareGlobalRelation
from pinneapple_physics.fokasnets.neural import (
    FokasPINN,
    TrainBudget,
    VanillaPINN,
    evaluate,
    train_model,
)

K = 2.0


def temperature(x, y):
    """``u*(x, y) = cos(2x) cosh(2(y - 1/2))``: harmonic, so ``-Delta u* = 0`` with no source."""
    return np.cos(K * np.asarray(x)) * np.cosh(K * (np.asarray(y) - 0.5))


def flux(x, y):
    """``d u* / d y``."""
    return np.cos(K * np.asarray(x)) * K * np.sinh(K * (np.asarray(y) - 0.5))


def boundary_flux(t, side):
    """The prescribed normal derivative on the two horizontal walls: ``-d_y u*`` on ``y = 0``, ``+d_y u*`` on ``y = 1``."""
    return (-1.0 if side == 0.0 else 1.0) * flux(t, np.full_like(np.asarray(t, dtype=np.float64), side))


# ── the problem: this is the part you write for your own case ────────────────────────────────────────────────────
PLATE = SquareCase(
    name="laplace_plate",
    source=lambda x, y: 0.0 * x,
    reaction=lambda u: u * 0.0,            # no reaction; the same lambdas work on NumPy arrays and torch tensors
    reaction_derivative=lambda u: u * 0.0,
    reaction_second=lambda u: u * 0.0,
    exact=temperature,
    neumann=boundary_flux,
    reference="steady conduction in a square plate, Dirichlet on x in {0, 1}, flux on y in {0, 1}",
)
# ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adam", type=int, default=1000)
    ap.add_argument("--quasi-newton", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    construction = SquareConstruction()
    relation = SquareGlobalRelation(construction, PLATE)

    floor = relation.trace_error_with_exact_solution()
    print(f"the construction alone recovers the missing trace with {floor['trace_error']:.2e} relative error")

    for cls in (VanillaPINN, FokasPINN):
        model = cls(construction, relation, hidden=(32, 32), seed=args.seed)
        train_model(model, TrainBudget(adam_iterations=args.adam, quasi_newton_iterations=args.quasi_newton,
                                       seed=args.seed, log_every=0))
        metrics = evaluate(model)
        print(f"{model.method:11s} " + "  ".join(f"{k} {v:.2e}" for k, v in metrics.items()))


if __name__ == "__main__":
    main()
