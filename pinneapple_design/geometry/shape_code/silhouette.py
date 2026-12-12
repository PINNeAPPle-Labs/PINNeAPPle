"""A shape on a fixed lattice, and the prism mesh every shape of a family extrudes to.

A *shape code* is only comparable across shapes if every shape is sampled on the same frame, so this module
owns that frame: :class:`SilhouetteGrid`, a rectangular lattice in **car lengths** (x from the nose, y from the
road -- the convention of :class:`pinneapple_design.geometry.gen.car2d.CarProfile`), a rasteriser that turns a
closed polygon into a boolean occupancy mask and a signed-distance field on that lattice, and
:func:`prism_mesh`, which extrudes the polygon into a closed triangle mesh so that a mesh-based geometric
check (``pinneapple_analysis.verification.geometry_ood_guardrail``) sees the *same* body the code is built
from.

    from pinneapple_design.geometry.shape_code import SilhouetteGrid, prism_mesh
    from pinneapple_design.geometry.gen.car2d import CarProfile
    grid = SilhouetteGrid()
    car = CarProfile(slant_deg=25.0, windshield_deg=35.0, hood=0.62, clearance=0.08,
                     diffuser_deg=4.0, nose=0.5)
    sdf = grid.sdf(car.outline())          # (ny, nx) float64, signed distance in cells, negative inside
    mask = grid.mask(car.outline())        # (ny, nx) bool
    mesh = prism_mesh(car.outline(), 0.1)  # closed triangle mesh, 0.1 car lengths thick

Conventions that matter for reproducibility
-------------------------------------------
* Arrays are returned ``(ny, nx)`` -- rows are y, columns are x -- and a code is the row-major flattening of
  that array. Every consumer in this package flattens the same way, so a code from one place decodes in
  another.
* Cell centres are ``x = (i + 0.5 - x_nose) / length_cells`` and ``y = (j + 0.5) / length_cells``, identical
  to ``CarProfile.mask``, so the grid can be placed on the same lattice an LBM run used. The default grid
  (``DEFAULT_GRID``) covers 1.20 car lengths from 0.09 lengths ahead of the nose to 0.11 behind the tail and
  0.45 lengths above the road at 64 cells per car length.
* The signed distance is ``distance_transform_edt(~mask) - distance_transform_edt(mask)``, in cells, negative
  inside -- the same definition ``CarProfile.sdf`` uses, applied to any polygon and not only the car.
* :func:`prism_mesh` triangulates each cap by **ear clipping** (:func:`triangulate_polygon`), not by a fan from
  the centroid, because the outlines are not star-shaped everywhere (the notch where the hood meets the
  windshield). The decomposition is exact and is checked against the shoelace area of the polygon: a
  triangulation that does not add up raises instead of quietly producing a mesh with the wrong surface.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt

from pinneapple_design.geometry.core.mesh import MeshData

__all__ = ["SilhouetteGrid", "DEFAULT_GRID", "prism_mesh", "triangulate_polygon",
           "polygon_area", "polygon_perimeter"]


@dataclass(frozen=True)
class SilhouetteGrid:
    """The fixed lattice one family's silhouettes are sampled on.

    Parameters
    ----------
    nx, ny : int
        Cells along x (chord) and y (height).
    length_cells : float
        Cells per car length -- the resolution of the raster, in the same units
        :class:`~pinneapple_design.geometry.gen.car2d.CarProfile` measures everything in.
    x_nose : float
        Cell coordinate of the leading edge of the frame (``x = 0`` car lengths), so the left edge of the
        lattice sits ``x_nose / length_cells`` lengths ahead of the nose.

    Raises
    ------
    ValueError
        If a dimension is not positive, or if the frame does not fit in the lattice.
    """

    nx: int = 78
    ny: int = 30
    length_cells: float = 64.0
    x_nose: float = 6.4

    def __post_init__(self) -> None:
        if self.nx < 2 or self.ny < 2:
            raise ValueError(f"a silhouette grid needs at least 2x2 cells, got {self.nx}x{self.ny}")
        if not np.isfinite(self.length_cells) or self.length_cells <= 0:
            raise ValueError(f"length_cells must be positive and finite, got {self.length_cells}")
        if not np.isfinite(self.x_nose):
            raise ValueError(f"x_nose must be finite, got {self.x_nose}")

    # -- the frame ---------------------------------------------------------

    def xs(self) -> np.ndarray:
        """Cell-centre x positions, in car lengths from the nose."""
        return (np.arange(self.nx) + 0.5 - self.x_nose) / self.length_cells

    def ys(self) -> np.ndarray:
        """Cell-centre y positions, in car lengths above the road."""
        return (np.arange(self.ny) + 0.5) / self.length_cells

    @property
    def shape(self) -> tuple[int, int]:
        """``(ny, nx)`` -- the shape of every array this grid returns."""
        return (self.ny, self.nx)

    @property
    def dim(self) -> int:
        """Number of cells in one flattened array."""
        return self.nx * self.ny

    # -- rasterisation -----------------------------------------------------

    def mask(self, outline: np.ndarray) -> np.ndarray:
        """Cells whose centre falls inside the closed polygon ``outline`` (``(n, 2)``, car lengths).

        Uses ``matplotlib.path.Path.contains_points`` -- the same rasteriser ``CarProfile.mask`` uses -- so a
        car silhouette produced here is the run's own mask on a different lattice.
        """
        from matplotlib.path import Path

        pts = np.asarray(outline, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
            raise ValueError(f"outline must be (n>=3, 2) points, got {pts.shape}")
        X, Y = np.meshgrid(self.xs(), self.ys(), indexing="xy")   # both (ny, nx)
        inside = Path(pts).contains_points(np.c_[X.ravel(), Y.ravel()])
        return inside.reshape(self.ny, self.nx)

    def sdf(self, outline: np.ndarray) -> np.ndarray:
        """Signed distance to the polygon's boundary in cells, negative inside, ``(ny, nx)``.

        The zero level set is the rasterised boundary, i.e. the accuracy is half a cell -- the same
        approximation ``CarProfile.sdf`` makes, kept identical so a code built here and a field stored by a
        run describe the same object.
        """
        return self.sdf_from_mask(self.mask(outline))

    @staticmethod
    def sdf_from_mask(mask: np.ndarray) -> np.ndarray:
        """Signed distance in cells from a boolean occupancy mask, negative inside."""
        m = np.asarray(mask, dtype=bool)
        return (distance_transform_edt(~m) - distance_transform_edt(m)).astype(np.float64)


#: The frame this package uses everywhere: 1.20 car lengths x 0.45 lengths at 64 cells per length (2340 cells),
#: wide enough for a car profile at any point of ``DESIGN_SPACE`` (body height 0.30 plus clearance at most 0.12)
#: and for an airfoil section of chord 1.0 centred at 0.20 lengths.
DEFAULT_GRID = SilhouetteGrid()


# ---------------------------------------------------------------------------
# Polygon geometry
# ---------------------------------------------------------------------------

def _open_ring(points: np.ndarray) -> np.ndarray:
    """``points`` without a repeated closing point and without repeated neighbours."""
    p = np.asarray(points, dtype=float)
    if len(p) > 1 and np.allclose(p[0], p[-1]):
        p = p[:-1]
    keep = np.ones(len(p), dtype=bool)
    keep[1:] = np.any(p[1:] != p[:-1], axis=1)
    return p[keep]


def polygon_area(points: np.ndarray) -> float:
    """Absolute area enclosed by a closed polygon, by the shoelace formula."""
    p = _open_ring(points)
    x, y = p[:, 0], p[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def polygon_perimeter(points: np.ndarray) -> float:
    """Length of a closed polygon's boundary."""
    p = _open_ring(points)
    return float(np.sum(np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)))


def triangulate_polygon(points: np.ndarray) -> np.ndarray:
    """Triangulate a simple closed polygon by ear clipping.

    Parameters
    ----------
    points : np.ndarray
        ``(n, 2)`` vertices in order (a repeated closing vertex is accepted and dropped).

    Returns
    -------
    np.ndarray
        ``(k, 3)`` integer indices into the vertex array, counter-clockwise, ``k = n - 2``.

    Raises
    ------
    ValueError
        If fewer than three distinct vertices remain, or if the polygon is not simple enough to clip (a
        self-intersection, or a vertex set whose every ear is blocked).

    Notes
    -----
    Ear clipping is used rather than a centroid fan because the car outline is not star-shaped at the hood /
    windshield notch, and rather than ``scipy.spatial.Delaunay`` on the vertices because a Delaunay
    triangulation of a concave polygon's vertices may omit a boundary edge. The result is exact: the returned
    triangles tile the polygon, which :func:`prism_mesh` verifies against :func:`polygon_area`.
    """
    p = _open_ring(points)
    n = len(p)
    if n < 3:
        raise ValueError(f"a polygon needs at least 3 distinct vertices, got {n}")
    signed = 0.5 * (np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1)))
    order = list(range(n)) if signed > 0 else list(range(n))[::-1]
    if signed == 0:
        raise ValueError("the polygon is degenerate (zero enclosed area)")

    scale = max(float(np.ptp(p[:, 0])), float(np.ptp(p[:, 1])), 1e-12)
    eps = 1e-12 * scale * scale
    tris: list[tuple[int, int, int]] = []
    guard = 0
    while len(order) > 3:
        m = len(order)
        for k in range(m):
            i0, i1, i2 = order[(k - 1) % m], order[k], order[(k + 1) % m]
            a, b, c = p[i0], p[i1], p[i2]
            cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if cross <= eps:                      # reflex or collinear: not an ear
                continue
            blocked = False
            for j in order:
                if j in (i0, i1, i2):
                    continue
                q = p[j]
                d1 = (b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0])
                d2 = (c[0] - b[0]) * (q[1] - b[1]) - (c[1] - b[1]) * (q[0] - b[0])
                d3 = (a[0] - c[0]) * (q[1] - c[1]) - (a[1] - c[1]) * (q[0] - c[0])
                if d1 > 0 and d2 > 0 and d3 > 0:   # strictly inside the candidate ear
                    blocked = True
                    break
            if blocked:
                continue
            tris.append((i0, i1, i2))
            order.pop(k)
            break
        else:                                     # a full pass found no ear
            raise ValueError("ear clipping stalled: the outline may self-intersect")
        guard += 1
        if guard > 4 * n:
            raise ValueError("ear clipping did not converge")
    tris.append((order[0], order[1], order[2]))
    return np.array(tris, dtype=np.int64)


def prism_mesh(outline: np.ndarray, thickness: float) -> MeshData:
    """Extrude a closed 2-D outline into a closed triangle mesh, ``thickness`` deep in z.

    The cap triangles come from :func:`triangulate_polygon`; the sides are one quad (two triangles) per
    outline edge, so the result is watertight: its surface area is exactly ``2 * area + perimeter *
    thickness`` and its enclosed volume exactly ``area * thickness``.

    Parameters
    ----------
    outline : np.ndarray
        ``(n, 2)`` closed polygon in car lengths (x from the nose, y above the road).
    thickness : float
        Depth in z, in car lengths.

    Returns
    -------
    MeshData
        ``2 * n + 2 * (n - 2)`` triangles over ``2 * n`` vertices, z from ``0`` to ``thickness``.

    Raises
    ------
    ValueError
        If ``thickness`` is not positive, or if the triangulated caps do not tile the polygon (the sum of the
        cap areas differs from the shoelace area by more than ``1e-9`` relative).
    """
    if not np.isfinite(thickness) or thickness <= 0:
        raise ValueError(f"thickness must be positive and finite, got {thickness}")
    p = _open_ring(outline)
    tris = triangulate_polygon(p)
    area = polygon_area(p)
    cap = float(np.sum(0.5 * np.abs(
        (p[tris[:, 1], 0] - p[tris[:, 0], 0]) * (p[tris[:, 2], 1] - p[tris[:, 0], 1])
        - (p[tris[:, 1], 1] - p[tris[:, 0], 1]) * (p[tris[:, 2], 0] - p[tris[:, 0], 0]))))
    if area <= 0 or abs(cap - area) > 1e-9 * max(area, 1.0):
        raise ValueError(f"the cap triangulation covers {cap!r} of a {area!r} polygon: not a simple outline")

    n = len(p)
    vertices = np.vstack([np.c_[p, np.zeros(n)], np.c_[p, np.full(n, float(thickness))]])
    faces = []
    for t in tris:                                   # caps: bottom wound the other way round
        faces.append((t[0], t[2], t[1]))
        faces.append((t[0] + n, t[1] + n, t[2] + n))
    for i in range(n):                               # sides, one quad per edge
        j = (i + 1) % n
        faces.append((i, j, j + n))
        faces.append((i, j + n, i + n))
    return MeshData(vertices=vertices, faces=np.array(faces, dtype=np.int64))
