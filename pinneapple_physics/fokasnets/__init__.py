"""FokasNets: Physics-Informed Neural Networks and Operators that complete their missing boundary data.

Paper: K. C. Georgiou, K. Shukla, A. S. Fokas, G. E. Karniadakis, "FokasNets: Completing missing boundary data in
Physics-Informed Neural Networks and Operators via the Global Relation", arXiv:2611.33549 (2026).

The Global Relation of the Fokas method (the unified transform) couples every boundary trace of a solution to the
source, the prescribed traces included. FokasNets use it as an extra solve inside training: the lift imposes the
Dirichlet data by construction, the network learns the interior correction, and the traces the lift cannot carry
are not trained but computed, as the values for which the current approximation satisfies the Global Relation.
"""
from __future__ import annotations

from .cases import SQUARE_CASES, manufactured_S, manufactured_S3, square_cubic, square_exponential
from .global_relation import CompletionResult, CompletionRule, SquareCase, SquareGlobalRelation
from .square import SideTrace, SquareConstruction, SquareTraces, gate

__all__ = [
    "SquareConstruction", "SquareTraces", "SideTrace", "gate",
    "SquareGlobalRelation", "SquareCase", "CompletionResult", "CompletionRule",
    "square_cubic", "square_exponential", "SQUARE_CASES", "manufactured_S", "manufactured_S3",
]
