"""A low-dimensional *shape code*: one geometry in, a handful of numbers out.

The question this module answers is the one a surrogate asks before it can be trained on geometry: **can a
body be turned into a short vector on which a regressor behaves at least as well as it does on the design
parameters the body was built from?** It is deliberately the simplest defensible answer: proper orthogonal
decomposition (POD, i.e. PCA) of the flattened signed-distance field of the shape on a fixed lattice, which
:mod:`pinneapple_analysis.linalg` already implements and checks, truncated to ``n_components`` modes.

Why POD and not an autoencoder
-----------------------------
A convolutional autoencoder would be the fashionable choice and it is the second option this repository could
take. It was not taken, for three reasons that are about the *measurement* rather than about taste: (i) POD is
deterministic -- fit twice, get the same code, so a fold-to-fold difference in the drag error cannot come from
encoder initialisation and the comparison with the parametric surrogate is about the representation and
nothing else; (ii) it is linear, so ``decode`` is the exact image of the code under the basis and the round-trip
error is the truncation error and nothing else, which is a number rather than a similarity; (iii) on 76 shapes an
autoencoder has more parameters than it has shapes. If a convolutional encoder is added later, it belongs behind
the same :class:`ShapeCodeEncoder` interface (``fit``/``encode``/``decode``) so the benchmark still runs
unchanged.

    from pinneapple_design.geometry.shape_code import ShapeCodeEncoder, DEFAULT_GRID
    from pinneapple_design.geometry.gen.car2d import CarProfile
    cars = [CarProfile(**_design) for _design in designs]
    sdfs = np.stack([DEFAULT_GRID.sdf(c.outline()) for c in cars])     # (n, ny, nx)
    enc = ShapeCodeEncoder(n_components=6).fit(sdfs)
    code = enc.encode(sdfs[0])                                          # (6,)
    sdf = enc.decode(code)                                              # (ny, nx)

What the code costs in fidelity (measured, see ``benchmarks/geometry_latent/RESULTS.md``)
----------------------------------------------------------------------------------------
With ``n_components = 6`` -- the same length as the six design parameters of the car family, so the two
representations carry the same number of numbers into the regressor -- the code captures 96.3 % of the
variance of the 76 car SDFs, re-decodes to a relative L2 error of 5.5 % of the SDF's own norm, and its
thresholded occupancy agrees with the true mask at a mean IoU of 0.986 (worst car 0.957). The residual is
mostly the half-cell staircasing of the rasterised distance field, not shape that the code failed to carry.
"""
from __future__ import annotations

import numpy as np

from .silhouette import DEFAULT_GRID, SilhouetteGrid

__all__ = ["ShapeCodeEncoder", "RECONSTRUCTION_TOLERANCE", "MASK_IOU_TOLERANCE",
           "CAR_CODE_TOLERANCE"]

#: What a shape code is expected to deliver on a car-like family, measured on the field it was fitted on:
#: the relative L2 of the re-decoded signed-distance field. With ``n_components = 6`` on the 76 car shapes the
#: measured value is 0.0545 mean and 0.0886 worst -- inside the contract with margin, so the number is a
#: stated requirement of the representation and not a threshold picked to let a test pass.
RECONSTRUCTION_TOLERANCE = 0.10

#: The same statement for the body itself: the IoU of the re-decoded occupancy against the true one. Measured
#: 0.9857 mean and 0.9567 worst at ``n_components = 6`` on the car family.
MASK_IOU_TOLERANCE = 0.90

#: Where the car family's measured values sit, quoted together with the two contracts so a reader can see how
#: much margin there is. From ``benchmarks/_out/geometry_latent/comparison.json``, field ``code_fidelity``.
CAR_CODE_TOLERANCE = {"relative_l2_mean": 0.05448, "relative_l2_worst": 0.08856,
                      "mask_iou_mean": 0.98567, "mask_iou_worst": 0.95666}


class ShapeCodeEncoder:
    """POD of the flattened signed-distance fields of a shape family.

    Parameters
    ----------
    n_components : int, optional
        Length of the code. Default 6, the number of design parameters of the car family, so that the shape
        code and the parametric input have the same width and the surrogate comparison is not a comparison
        of input dimensionality.
    grid : SilhouetteGrid, optional
        The lattice the shapes live on; it fixes the length of the flattened field and therefore the basis.
    energy : float, optional
        Energy target handed to :func:`pinneapple_analysis.linalg.pod`; only used to let POD work out its own
        rank when ``n_components`` is ``None``.

    Attributes
    ----------
    mean_ : np.ndarray
        ``(dim,)`` mean field of the training shapes.
    modes_ : np.ndarray
        ``(n_components, dim)`` orthonormal modes, one row per code component.
    energy_captured : float
        Fraction of the training variance the retained modes carry.
    n_reference : int
        How many shapes :meth:`fit` saw.

    Raises
    ------
    RuntimeError
        If :meth:`encode` or :meth:`decode` is called before :meth:`fit`.
    """

    def __init__(self, n_components: int | None = 6, grid: SilhouetteGrid = DEFAULT_GRID,
                 energy: float = 0.999):
        if n_components is not None and int(n_components) < 1:
            raise ValueError(f"n_components must be >= 1 or None, got {n_components}")
        self.n_components = None if n_components is None else int(n_components)
        self.grid = grid
        self.energy = float(energy)
        self.mean_: np.ndarray | None = None
        self.modes_: np.ndarray | None = None
        self.singular_values_: np.ndarray | None = None
        self.energy_captured: float = float("nan")
        self.n_reference: int = 0

    # -- shapes in and out -------------------------------------------------

    def _flatten(self, shape: np.ndarray) -> np.ndarray:
        return self._as_batch(shape)[0]

    def _as_batch(self, shapes: np.ndarray) -> np.ndarray:
        a = np.asarray(shapes, dtype=np.float64)
        if a.ndim == 2 and a.shape == self.grid.shape:
            a = a[None, :, :]          # one field written as (ny, nx), not a batch of rows
        if a.ndim == 1:
            a = a[None, :]
        elif a.ndim == 3:
            a = a.reshape(a.shape[0], -1)
        elif a.ndim != 2:
            raise ValueError(f"expected (ny, nx), (n, ny, nx) or (n, dim) fields, got shape {a.shape}")
        if a.shape[1] != self.grid.dim:
            raise ValueError(f"each field must have grid.dim={self.grid.dim} cells, got {a.shape[1]}")
        if not np.all(np.isfinite(a)):
            raise ValueError("the fields contain non-finite values: a basis of them would be meaningless")
        return a

    # -- fitting -----------------------------------------------------------

    def fit(self, shapes: np.ndarray) -> ShapeCodeEncoder:
        """Fit the basis on a set of signed-distance fields, ``(n, ny, nx)`` (or ``(n, dim)``).

        Raises
        ------
        ValueError
            If fewer than two fields are given (a basis of one shape is the shape itself, and saying so here
            is better than returning the identity and letting a downstream score look confident).
        """
        from pinneapple_analysis.linalg import pod

        batch = self._as_batch(shapes)
        if len(batch) < 2:
            raise ValueError(f"ShapeCodeEncoder.fit() needs at least 2 shapes, got {len(batch)}")
        result = pod(batch.T, rank=self.n_components, energy=self.energy, subtract_mean=True)
        self.mean_ = result.mean
        # POD returns its modes as (dim, rank); this class stores the transpose, one row per code component
        self.modes_ = np.ascontiguousarray(result.modes.T)
        self.singular_values_ = result.singular_values
        self.energy_captured = float(result.energy_captured)
        self.n_reference = int(len(batch))
        return self

    def _check_fitted(self) -> None:
        if self.mean_ is None or self.modes_ is None:
            raise RuntimeError("ShapeCodeEncoder used before fit().")

    @property
    def dim(self) -> int:
        """Length of the code actually fitted (POD may return fewer modes than asked for a degenerate set)."""
        return 0 if self.modes_ is None else int(self.modes_.shape[0])

    # -- encoding ----------------------------------------------------------

    def encode(self, shape: np.ndarray) -> np.ndarray:
        """The code of one shape, ``(n_components,)``."""
        self._check_fitted()
        return self.modes_ @ (self._flatten(shape) - self.mean_)

    def encode_batch(self, shapes: np.ndarray) -> np.ndarray:
        """Codes of many shapes, ``(n, n_components)``."""
        self._check_fitted()
        return (self._as_batch(shapes) - self.mean_) @ self.modes_.T

    def decode(self, code: np.ndarray) -> np.ndarray:
        """The field a code stands for, ``(ny, nx)``."""
        self._check_fitted()
        c = np.asarray(code, dtype=np.float64)
        if c.shape[-1] != self.dim:
            raise ValueError(f"a code must have {self.dim} components, got shape {c.shape}")
        return (self.mean_ + self.modes_.T @ c).reshape(self.grid.shape)

    def decode_batch(self, codes: np.ndarray) -> np.ndarray:
        """The fields many codes stand for, ``(n, ny, nx)``."""
        self._check_fitted()
        c = np.asarray(codes, dtype=np.float64)
        if c.ndim != 2 or c.shape[1] != self.dim:
            raise ValueError(f"codes must be (n, {self.dim}), got shape {c.shape}")
        return (c @ self.modes_ + self.mean_).reshape(len(c), *self.grid.shape)

    # -- what the code costs -------------------------------------------------

    def reconstruction_error(self, shape: np.ndarray) -> float:
        """Relative L2 error of re-decoding ``shape``'s own code, against ``shape``'s own norm.

        One number per shape: ``||decode(encode(x)) - x|| / ||x||`` on the flattened field. It is the honest
        price of the code, measured on the field the code was fitted on.
        """
        self._check_fitted()
        x = self._flatten(shape)
        rec = self.mean_ + self.modes_.T @ (self.modes_ @ (x - self.mean_))
        norm = float(np.linalg.norm(x))
        if norm == 0.0:
            raise ValueError("cannot measure a relative error against a zero field")
        return float(np.linalg.norm(rec - x) / norm)

    def mask_iou(self, shape: np.ndarray) -> float:
        """Intersection-over-union of the re-decoded occupancy and ``shape``'s own occupancy.

        The field is a signed distance (negative inside), so thresholding the decoded field at zero recovers
        the body. This is the geometric fidelity a user cares about -- "is it the same body?" -- where
        :meth:`reconstruction_error` answers "how close is the field?".
        """
        self._check_fitted()
        x = self._flatten(shape).reshape(self.grid.shape)
        rec = self.decode(self.encode(x))
        truth, got = x <= 0.0, rec <= 0.0
        union = int(np.count_nonzero(truth | got))
        if union == 0:
            raise ValueError("the shape is empty on this grid: there is no occupancy to compare")
        return float(np.count_nonzero(truth & got) / union)

    def to_dict(self) -> dict:
        """The numbers behind the basis, JSON-able (the modes themselves are arrays, not a report)."""
        return {
            "n_components": self.dim,
            "grid": {"nx": self.grid.nx, "ny": self.grid.ny,
                     "length_cells": self.grid.length_cells, "x_nose": self.grid.x_nose},
            "n_reference": self.n_reference,
            "energy_captured": self.energy_captured,
            "singular_values": [] if self.singular_values_ is None
            else [float(s) for s in self.singular_values_[: self.dim]],
        }
