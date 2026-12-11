"""Shape codes: a body on a fixed lattice, turned into a handful of numbers a surrogate can use.

The three pieces, and what each answers:

* :class:`~pinneapple_design.geometry.shape_code.silhouette.SilhouetteGrid` -- one fixed frame for every shape
  of a family (occupancy mask and signed-distance field, in car lengths), plus
  :func:`~pinneapple_design.geometry.shape_code.silhouette.prism_mesh`, the closed triangle mesh the same body
  extrudes to, so a mesh-based geometric check sees the identical body.
* :class:`ShapeCodeEncoder` -- POD of the flattened signed-distance fields: ``fit``/``encode``/``decode``, with
  the round-trip price measured on the shape itself (relative L2 of the field, IoU of the occupancy).
* ``run_surrogate_comparison`` -- the parametric and the shape-code surrogate trained through one code path on
  identical folds, with the paired difference and its bootstrap interval.

The measured families live in :mod:`~pinneapple_design.geometry.shape_code.families`: the 76 ``car_lbm``
designs with their measured drag (in distribution) and declared NACA 4-digit sections (out of distribution).
docs/guides/geometry_latent_codes.md, and the numbers regenerate with
``python -m benchmarks.geometry_latent.run``.
"""
from __future__ import annotations

from .compare import (
    SurrogateOutcome,
    bootstrap_mean_ci,
    fit_ridge,
    folds,
    predict_ridge,
    regression_scores,
    run_surrogate_comparison,
)
from .encoder import (
    CAR_CODE_TOLERANCE,
    MASK_IOU_TOLERANCE,
    RECONSTRUCTION_TOLERANCE,
    ShapeCodeEncoder,
)
from .families import (
    AIRFOIL_CHORD_LINE_Y,
    AIRFOIL_RANGES,
    BLUFF_BODY_RANGES,
    CAR_DESIGN_KEYS,
    CarLbmDataset,
    airfoil_designs,
    airfoil_outline,
    airfoil_silhouettes,
    bluff_body_designs,
    bluff_body_outline,
    car_lbm_dataset,
    car_lbm_root,
    car_outline,
    car_silhouettes,
    design_matrix,
    family_outlines,
    family_silhouettes,
)
from .silhouette import (
    DEFAULT_GRID,
    SilhouetteGrid,
    polygon_area,
    polygon_perimeter,
    prism_mesh,
    triangulate_polygon,
)

__all__ = [
    "SilhouetteGrid",
    "DEFAULT_GRID",
    "prism_mesh",
    "triangulate_polygon",
    "polygon_area",
    "polygon_perimeter",
    "ShapeCodeEncoder",
    "RECONSTRUCTION_TOLERANCE",
    "MASK_IOU_TOLERANCE",
    "CAR_CODE_TOLERANCE",
    "CarLbmDataset",
    "CAR_DESIGN_KEYS",
    "car_lbm_root",
    "AIRFOIL_RANGES",
    "AIRFOIL_CHORD_LINE_Y",
    "BLUFF_BODY_RANGES",
    "car_lbm_dataset",
    "car_outline",
    "car_silhouettes",
    "design_matrix",
    "airfoil_outline",
    "airfoil_designs",
    "airfoil_silhouettes",
    "bluff_body_outline",
    "bluff_body_designs",
    "family_silhouettes",
    "family_outlines",
    "fit_ridge",
    "predict_ridge",
    "regression_scores",
    "folds",
    "bootstrap_mean_ci",
    "SurrogateOutcome",
    "run_surrogate_comparison",
]
