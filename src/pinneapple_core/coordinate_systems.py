"""Coordinate systems, and the scale factors a differential operator needs in them.

A domain says *where* a problem lives; a coordinate system says *how a point is named*. They are separate
because the same region can be described in more than one frame — a pipe is a box in cylindrical
coordinates and an annulus in Cartesian ones — and because the operators change with the frame even when
the region does not.

The three systems here are the orthogonal ones a solver actually uses. What each one provides is the
:meth:`CoordinateSystem.scale_factors` — the ``h_i`` in ``ds² = h_1²dq_1² + h_2²dq_2² + h_3²dq_3²`` — because
that is the single quantity a gradient, a divergence or a Laplacian needs in order to be written in the
frame, and the one that is silently wrong when someone reuses a Cartesian operator in a cylindrical case.
The factors are returned as functions of the coordinates, not as numbers, since two of the three depend on
where you are.

    >>> from pinneapple_core.coordinate_systems import CoordinateSystem
    >>> cyl = CoordinateSystem.cylindrical()
    >>> cyl.to_cartesian([[1.0, 0.0, 0.0]])          # (r, theta, z) -> (x, y, z)
    array([[1., 0., 0.]])
    >>> h = cyl.scale_factors([2.0, 0.0, 0.0])        # at r = 2
    >>> [round(float(v), 6) for v in h]
    [1.0, 2.0, 1.0]

Angles are radians everywhere. A system whose angles are degrees is not offered, because the conversion
would have to guess, and guessing is how a 2π factor goes missing.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

#: The orthogonal systems this module knows, and how many coordinates each one takes.
KINDS: dict[str, int] = {"cartesian": 3, "cylindrical": 3, "spherical": 3}


class CoordinateSystem:
    """A named orthogonal frame, with the conversions and the scale factors that go with it."""

    def __init__(self, kind: str = "cartesian", *, name: str | None = None, origin: Sequence[float] | None = None) -> None:
        if kind not in KINDS:
            raise ValueError(
                f"kind must be one of {', '.join(KINDS)}; got {kind!r}. A frame this module cannot "
                "convert is a frame whose operators would be wrong."
            )
        self.kind = kind
        # ``name or kind`` would turn an explicit "" into the kind and make the check below dead code;
        # only an absent name defaults
        self.name = kind if name is None else name
        if not self.name:
            raise ValueError("a coordinate system needs a name: two frames in one problem must be told apart")
        self.origin = np.zeros(3) if origin is None else np.asarray(origin, dtype=np.float64)
        if self.origin.shape != (3,):
            raise ValueError(f"origin must have three components; got shape {self.origin.shape}")

    # -- constructors --------------------------------------------------------
    @classmethod
    def cartesian(cls, **kwargs) -> CoordinateSystem:
        return cls("cartesian", **kwargs)

    @classmethod
    def cylindrical(cls, **kwargs) -> CoordinateSystem:
        return cls("cylindrical", **kwargs)

    @classmethod
    def spherical(cls, **kwargs) -> CoordinateSystem:
        return cls("spherical", **kwargs)

    # -- properties ----------------------------------------------------------
    @property
    def dim(self) -> int:
        return KINDS[self.kind]

    @property
    def coordinates(self) -> tuple[str, ...]:
        """The coordinate names, in the order the arrays are expected."""
        return {
            "cartesian": ("x", "y", "z"),
            "cylindrical": ("r", "theta", "z"),
            "spherical": ("r", "theta", "phi"),
        }[self.kind]

    @property
    def is_orthogonal(self) -> bool:
        return True  # the three kinds above are; a curvilinear frame would have to say otherwise

    # -- conversions ---------------------------------------------------------
    def to_cartesian(self, points: Sequence[Sequence[float]]) -> np.ndarray:
        """The same points in Cartesian coordinates, with the origin applied."""
        q = self._as_points(points)
        if self.kind == "cartesian":
            out = q
        elif self.kind == "cylindrical":
            r, theta, z = q[:, 0], q[:, 1], q[:, 2]
            out = np.stack([r * np.cos(theta), r * np.sin(theta), z], axis=1)
        else:  # spherical: r, theta from the z axis, phi around it
            r, theta, phi = q[:, 0], q[:, 1], q[:, 2]
            out = np.stack(
                [r * np.sin(theta) * np.cos(phi), r * np.sin(theta) * np.sin(phi), r * np.cos(theta)], axis=1
            )
        return out + self.origin

    def from_cartesian(self, points: Sequence[Sequence[float]]) -> np.ndarray:
        """The inverse of :meth:`to_cartesian`."""
        xyz = self._as_points(points) - self.origin
        if self.kind == "cartesian":
            return xyz
        if self.kind == "cylindrical":
            r = np.hypot(xyz[:, 0], xyz[:, 1])
            return np.stack([r, np.arctan2(xyz[:, 1], xyz[:, 0]), xyz[:, 2]], axis=1)
        r = np.linalg.norm(xyz, axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            theta = np.arccos(np.clip(xyz[:, 2] / np.where(r == 0, 1.0, r), -1.0, 1.0))
        phi = np.arctan2(xyz[:, 1], xyz[:, 0])
        return np.stack([r, theta, phi], axis=1)

    # -- what an operator needs ----------------------------------------------
    def scale_factors(self, at: Sequence[float]) -> np.ndarray:
        """``(h_1, h_2, h_3)`` at one point, in this frame.

        These are the factors that turn coordinate derivatives into physical ones: ``grad f`` has
        ``(1/h_i) df/dq_i`` as its components, and the Laplacian carries them twice. Returning them as a
        function of the point is the whole reason this is not a constant.
        """
        q = np.asarray(at, dtype=np.float64).reshape(-1)
        if q.shape != (self.dim,):
            raise ValueError(f"a point in {self.kind} coordinates has {self.dim} components; got {q.shape}")
        if self.kind == "cartesian":
            return np.ones(3)
        if self.kind == "cylindrical":
            r = q[0]
            if r < 0:
                raise ValueError(f"a cylindrical radius cannot be negative; got r={r}")
            return np.array([1.0, r, 1.0])
        r, theta = q[0], q[1]
        if r < 0:
            raise ValueError(f"a spherical radius cannot be negative; got r={r}")
        return np.array([1.0, r, r * np.sin(theta)])

    def jacobian_determinant(self, at: Sequence[float]) -> float:
        """The volume element at one point: the product of the scale factors."""
        return float(np.prod(self.scale_factors(at)))

    # -- helpers -------------------------------------------------------------
    def _as_points(self, points: Sequence[Sequence[float]]) -> np.ndarray:
        q = np.asarray(points, dtype=np.float64)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        if q.ndim != 2 or q.shape[1] != self.dim:
            raise ValueError(f"points must have shape (N, {self.dim}) in {self.kind} coordinates; got {q.shape}")
        return q

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CoordinateSystem):
            return NotImplemented
        return self.kind == other.kind and self.name == other.name and np.array_equal(self.origin, other.origin)

    def __hash__(self) -> int:
        return hash((self.kind, self.name, tuple(self.origin.tolist())))

    def __repr__(self) -> str:
        return f"CoordinateSystem({self.kind!r}, name={self.name!r}, origin={self.origin.tolist()})"
