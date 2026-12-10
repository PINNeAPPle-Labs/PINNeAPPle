"""The dataset factory: a design space in, a reproducible dataset plan out, with its provenance (#2023, #2025).

Three pieces, each usable on its own and one command that composes them:

* :mod:`pinneapple_data.factory.design` -- parameters with bounds, the constraints that make a design valid, and a
  seeded Sobol'/LHS sample that refuses invalid points and drops duplicates by a stable geometry hash;
* :mod:`pinneapple_data.factory.solvers` -- the capability matrix of the solvers the library drives, and a
  deterministic, explainable ranking of them against a request (the reason beside every row, no model in the loop);
* :mod:`pinneapple_data.factory.manifest` -- the versioned document that records the inputs, the outputs and their
  SHA-256, so ``verify()`` answers "is this the dataset I built".

    python -m pinneapple_data.factory matrix
    python -m pinneapple_data.factory recommend --physics cfd --dimension 3 --transient
    python -m pinneapple_data.factory plan --space pipe --n 100 --seed 7 --out runs/pipe
    python -m pinneapple_data.factory verify runs/pipe
"""
from .design import Bounds, Constraint, Design, DesignError, DesignSpace, Parameter, Sample
from .manifest import Entry, Manifest, ManifestError, sha256_of
from .plan import design_table, plan, verify, write_design_table
from .solvers import MATRIX, Need, Ranked, Recommendation, SolverCapability, matrix_table, recommend

__all__ = [
    "Bounds", "Constraint", "Design", "DesignError", "DesignSpace", "Parameter", "Sample",
    "Entry", "Manifest", "ManifestError", "sha256_of",
    "design_table", "plan", "verify", "write_design_table",
    "MATRIX", "Need", "Ranked", "Recommendation", "SolverCapability", "matrix_table", "recommend",
]
