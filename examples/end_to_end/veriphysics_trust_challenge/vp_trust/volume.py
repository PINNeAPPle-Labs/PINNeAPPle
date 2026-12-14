"""The volume the models are asked about: one fixed lattice, sampled from the solver and resampled by the models.

Why a lattice and not the solver's own cells: the surrogate has to answer on the same points for every design, and
two designs have different meshes (snappyHexMesh rebuilds them). A structured lattice in the fluid gives every design
the same points, so one model's field can be subtracted from another's, from the reference's, and from a perturbed
copy -- which is what the checks do.

The lattice covers the half model (y >= 0, symmetry plane at y = 0); :func:`full` mirrors it to the full width for
drawing and for the derivatives that need a symmetric stencil at y = 0.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import config

__all__ = ["Lattice", "lattice", "sample_case", "save_volume", "load_volume", "full", "speed", "vorticity",
           "interpolator", "slice_plane", "streamlines", "wall_samples"]


@dataclass(frozen=True)
class Lattice:
    xs: np.ndarray
    ys: np.ndarray
    zs: np.ndarray

    @property
    def shape(self) -> tuple[int, int, int]:
        return (len(self.xs), len(self.ys), len(self.zs))

    @property
    def points(self) -> np.ndarray:
        """(n, 3) in C order: the same order every array in the example uses."""
        X, Y, Z = np.meshgrid(self.xs, self.ys, self.zs, indexing="ij")
        return np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)

    @property
    def spacing(self) -> tuple[float, float, float]:
        return (float(self.xs[1] - self.xs[0]), float(self.ys[1] - self.ys[0]), float(self.zs[1] - self.zs[0]))

    def grid(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(values).reshape(self.shape)

    def to_dict(self) -> dict[str, Any]:
        return {"x": [float(v) for v in self.xs], "y": [float(v) for v in self.ys], "z": [float(v) for v in self.zs]}

    @classmethod
    def from_config(cls) -> Lattice:
        cfg = config.load()["lattice"]
        return cls(np.linspace(*cfg["x"]), np.linspace(*cfg["y"]), np.linspace(*cfg["z"]))


_LATTICE: Lattice | None = None


def lattice() -> Lattice:
    global _LATTICE
    if _LATTICE is None:
        _LATTICE = Lattice.from_config()
    return _LATTICE


# ── sampling the solver ─────────────────────────────────────────────────────────────────────────────────────
def sample_case(case: str, lat: Lattice | None = None) -> dict[str, np.ndarray]:
    """Velocity, kinematic pressure and the fluid mask on the lattice, from a finished OpenFOAM case.

    ``CaseFields.sample`` interpolates from the six nearest cell centres (inverse distance), and returns the distance
    to the nearest centre in units of that cell's size: a point with a value above 1 has no cell of its own and lies
    inside the body, which is how the solid mask is built -- not by a ray test against a second copy of the geometry.
    """
    from pinneapple_simulation.numerical_solvers.external_flow import CaseFields

    lat = lat or lattice()
    cf = CaseFields(case)
    U, p, dist = cf.sample(lat.points)
    return {"U": np.asarray(U, dtype=np.float32), "p": np.asarray(p, dtype=np.float32),
            "inside": np.asarray(dist > 1.0), "cells": np.array([cf.n_cells])}


def wall_samples(case: str, params: dict[str, float]) -> dict[str, np.ndarray]:
    """Skin Cp, Cf, y+ and coordinates on the field template of the design (1751 points), plus the dense surface.

    Reads the same reconstructed case as :func:`sample_case`; the template resampling is the one the study already
    uses (``AhmedAero._cp_on_vertices``-equivalent nearest-wall-face lookup), so a surface field from this campaign and
    one from the committed campaign land on identical points.
    """
    from scipy.spatial import cKDTree

    from pinneapple_autolab.domains import ahmed as A
    from pinneapple_simulation.numerical_solvers.external_flow import CaseFields

    cf = CaseFields(case)
    q = 0.5 * float(params["speed"]) ** 2
    patch = next(p for p in cf.patches() if p["name"] == "ahmed")
    w = cf.wall(patch, 1.5e-5, q)
    V = A.field_vertices(params)
    _, j = cKDTree(w["xyz"]).query(V)
    Vd, Fd = A.make_body(params, dense=True)
    _, jd = cKDTree(w["xyz"]).query(Vd)
    return {"xyz": w["xyz"], "cp": w["cp"], "cf": w["cf"], "yplus": w["yplus"],
            "template_points": V, "template_cp": w["cp"][j], "template_cf": w["cf"][j],
            "surface_points": Vd, "surface_faces": Fd, "surface_cp": w["cp"][jd], "surface_cf": w["cf"][jd],
            "regions": np.asarray(A.region_of(V, params), dtype=str)}


def save_volume(path: str, vol: dict[str, np.ndarray], meta: dict[str, Any] | None = None) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {}
    for k, v in vol.items():
        if not isinstance(v, (np.ndarray, list, tuple)):
            continue
        a = np.asarray(v)
        payload[k] = a.astype(str) if a.dtype == object else a      # no pickled arrays in an evidence file
    if meta is not None:
        payload["meta"] = np.array(json.dumps(meta, default=float))
    np.savez_compressed(path, **payload)
    return path


def load_volume(path: str) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as d:
        out: dict[str, Any] = {k: d[k] for k in d.files if k != "meta"}
        out["meta"] = json.loads(str(d["meta"])) if "meta" in d.files else {}
    return out


# ── the full width ─────────────────────────────────────────────────────────────────────────────────────────
def full(lat: Lattice, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mirror a scalar half field to the full width: ``(y coordinates, values with a 2*ny-1 middle axis)``.

    The symmetry plane itself is not duplicated. A vector field is mirrored with :func:`full_vector`, whose spanwise
    component changes sign across the plane.
    """
    g = lat.grid(values)
    ys_full = np.concatenate([-lat.ys[:0:-1], lat.ys])
    return ys_full, np.concatenate([g[:, :0:-1], g], axis=1)


def full_vector(lat: Lattice, U: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The mirrored full-width velocity: (n_x, 2 n_y - 1, n_z, 3). u_x and u_z even in y, u_y odd in y."""
    g = np.asarray(U, dtype=float).reshape(lat.shape + (3,))
    ys_full = np.concatenate([-lat.ys[:0:-1], lat.ys])
    left = g[:, :0:-1].copy()
    left[..., 1] *= -1.0
    return ys_full, np.concatenate([left, g], axis=1)


def speed(U: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.asarray(U, dtype=float), axis=-1)


def vorticity(lat: Lattice, U: np.ndarray) -> dict[str, np.ndarray]:
    """Vorticity of a half-lattice velocity field, in 1/s, on the full width.

    Central differences on the lattice (second order inside, first order at the boundary), computed on the mirrored
    full field so that the symmetry plane y = 0 gets a centred stencil. The spanwise component ``wz`` is odd in y
    and ``wy`` even, which the mirror gives for free.
    """
    ys_full, g = full_vector(lat, U)
    dx, dy, dz = lat.spacing

    def d(a, axis):
        return np.gradient(a, axis=axis, edge_order=2) / (dx, dy, dz)[axis]

    ux, uy, uz = g[..., 0], g[..., 1], g[..., 2]
    return {"wx": d(uz, 1) - d(uy, 2), "wy": d(ux, 2) - d(uz, 0), "wz": d(uy, 0) - d(ux, 1), "ys": ys_full}


# ── queries on a field ───────────────────────────────────────────────────────────────────────────────────
def interpolator(lat: Lattice, U: np.ndarray, outside: np.ndarray | None = None):
    """Trilinear interpolation of a half-lattice velocity field, for tracing streamlines.

    The field is mirrored to the full width first, so a streamline seeded at y < 0 is the mirror of one at y > 0 and
    the symmetry plane is not a boundary. Points outside the lattice return the nearest boundary value.
    """
    from scipy.interpolate import RegularGridInterpolator

    ys_full, g = full_vector(lat, U)
    if outside is not None:
        mask = full(lat, outside.astype(float))[1] > 0.5
        g = np.where(mask[..., None], 0.0, g)            # a body cell carries no flow: seeds stop there
    it = RegularGridInterpolator((lat.xs, ys_full, lat.zs), g, bounds_error=False, fill_value=None)
    return lambda P: it(np.clip(np.atleast_2d(P), [lat.xs[0], ys_full[0], lat.zs[0]],
                                [lat.xs[-1], ys_full[-1], lat.zs[-1]]))


def streamlines(lat: Lattice, U: np.ndarray, seeds: np.ndarray, *, h: float = 0.006, n_steps: int = 900,
                inside: np.ndarray | None = None, mirror: bool = True) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """RK4 streamlines of a steady velocity field, with the speed along each line.

    A *steady* field: the lines are computed from the predicted velocity, not advected in time, so the animation built
    from them shows a steady flow -- which is what the reference is and what the film says it is.
    """
    vel = interpolator(lat, U, inside)
    lines, speeds = [], []
    for s in seeds:
        P = np.asarray(s, float)
        pts, sp = [P.copy()], [float(np.linalg.norm(vel(P[None])[0]))]
        for _ in range(n_steps):
            v1 = vel(P[None])[0]
            n1 = np.linalg.norm(v1)
            if n1 < 1e-3:
                break
            v2 = vel((P + 0.5 * h * v1 / n1)[None])[0]
            n2 = np.linalg.norm(v2)
            v3 = vel((P + 0.5 * h * v2 / max(n2, 1e-9))[None])[0]
            n3 = np.linalg.norm(v3)
            v4 = vel((P + h * v3 / max(n3, 1e-9))[None])[0]
            n4 = np.linalg.norm(v4)
            P = P + h * (v1 / n1 + 2 * v2 / max(n2, 1e-9) + 2 * v3 / max(n3, 1e-9) + v4 / max(n4, 1e-9)) / 6.0
            if not (lat.xs[0] <= P[0] <= lat.xs[-1] and lat.zs[0] <= P[2] <= lat.zs[-1]):
                break
            pts.append(P.copy())
            sp.append(float(n4))
        if len(pts) > 3:
            lines.append(np.array(pts))
            speeds.append(np.array(sp))
    if mirror:
        lines += [L * np.array([1.0, -1.0, 1.0]) for L in lines]
        speeds += speeds
    return lines, speeds


def slice_plane(lat: Lattice, field: np.ndarray, *, kind: str, value: float = 0.0) -> tuple[np.ndarray, ...]:
    """A plane of a lattice field: ``kind`` is ``"x"``, ``"y"`` (the symmetry / mid plane) or ``"z"``.

    Returns ``(origin, u, v, grid)`` in the same convention the studio scenes use: the plane is spanned by two of the
    axes and ``grid`` is the field on it.
    """
    g = lat.grid(field)
    i = int(np.argmin(np.abs({"x": lat.xs, "y": lat.ys, "z": lat.zs}[kind] - value)))
    if kind == "y":
        return (np.array([lat.xs[0], lat.ys[i], lat.zs[0]]), np.array([lat.xs[-1] - lat.xs[0], 0.0, 0.0]),
                np.array([0.0, 0.0, lat.zs[-1] - lat.zs[0]]), g[:, i, :])
    if kind == "x":
        return (np.array([lat.xs[i], lat.ys[0], lat.zs[0]]), np.array([0.0, lat.ys[-1] - lat.ys[0], 0.0]),
                np.array([0.0, 0.0, lat.zs[-1] - lat.zs[0]]), g[i, :, :])
    raise ValueError(f"slice kind {kind!r}: use 'y' or 'x'")
