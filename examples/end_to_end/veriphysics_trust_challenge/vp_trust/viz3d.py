"""The three-dimensional scenes: the body with its skin pressure, the streamlines of a predicted field, the wake plane.

The geometry, the streamline tracer and the renderer are the library's (``pinneapple_tools.visualization.studio`` and
:mod:`pinneapple_autolab.domains.ahmed`); what this module adds is the assembly: one function that turns a
:class:`~vp_trust.checks.FieldCase` into a scene whose every number came from that field and nothing else.

A scene built from a prediction contains only what the prediction contains: the streamlines are integrated through the
predicted velocity (a steady field: the lines are trajectories of a steady solution, not a time series), and the wake
plane is sampled from the predicted lattice. The reference is built the same way from the solver's field, so the two
pictures are the same picture of two different answers.
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np

from . import volume
from .checks import FieldCase

__all__ = ["scene", "render", "seeds", "FIELD_VIEWS"]


def _body(params: dict[str, float]):
    from pinneapple_autolab.domains.ahmed import make_body, template_faces
    V, F, jj = template_faces(params)
    Vd, Fd = make_body(params, dense=True)
    return Vd, Fd, jj


def seeds(lat: volume.Lattice, n_y: int = 7, n_z: int = 4, x: float = -0.42) -> np.ndarray:
    """A rake of seed points upstream of the body, covering the half width and the height above the road."""
    ys = np.linspace(0.02, lat.ys[-1] * 0.85, n_y)
    zs = np.linspace(0.06, lat.zs[-1] * 0.85, n_z)
    X, Y, Z = np.meshgrid([x], ys, zs, indexing="ij")
    return np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)


def scene(field: FieldCase, *, with_lines: bool = True, with_wake: bool = True, label: str | None = None,
          wake_x: float = 1.25):
    """A studio scene of one answer: body with Cp, streamlines coloured by speed, the wake plane.

    ``wake_x`` is the station of the cross-flow plane, in body lengths behind the nose (1.25 L is about a quarter of a
    length behind the base, the station the Ahmed literature reports the vortices at).
    """
    from pinneapple_tools.visualization.studio.scene import Scene, Surface

    lat = volume.lattice()
    V, F, jj = _body(field.params)
    cp = None if field.cp is None else np.asarray(field.cp, float)[jj]
    srf = Surface("ahmed", V, F, "paint", fields={"cp": cp} if cp is not None else {})
    sc = Scene([srf], title=label or field.id)
    speed = volume.speed(field.U)
    if with_lines:
        lines, speeds = volume.streamlines(lat, field.U, seeds(lat), inside=field.inside)
        if lines:
            sc.add_lines(lines, speeds, label="Speed |U| (m/s)", cmap="speed")
    if with_wake:
        omega = volume.vorticity(lat, field.U)
        i = int(np.argmin(np.abs(lat.xs - wake_x)))
        plane = np.asarray(omega["wx"][i], float)
        origin = np.array([lat.xs[i], -lat.ys[-1], lat.zs[0]])
        sc.add_slice("wake: streamwise vorticity", origin, np.array([0.0, 2 * lat.ys[-1], 0.0]),
                     np.array([0.0, 0.0, lat.zs[-1] - lat.zs[0]]), plane, label="wx (1/s)", group="wake")
        ys2, sp_full = volume.full(lat, speed)
        sc.add_slice("wake: speed", origin, np.array([0.0, 2 * lat.ys[-1], 0.0]),
                     np.array([0.0, 0.0, lat.zs[-1] - lat.zs[0]]), np.asarray(sp_full[i], float),
                     label="|U| (m/s)", group="wake")
    return sc


FIELD_VIEWS = {
    "cp": dict(field="cp", field_range=(-1.4, 1.0), cmap="rdbu", view="iso_back"),
    "speed": dict(field="speed", cmap="viridis", view="iso"),
}


def render(sc: Any, path: str, *, size: tuple[int, int] = (1600, 900), samples: int = 32, view: str = "iso",
           field: str | None = "cp", field_range: tuple[float, float] | None = None, cmap: str = "rdbu",
           lines: bool = True, floor: bool = True) -> str:
    """One still through Blender Cycles, from the command line (``bpy`` is not in this interpreter)."""
    import pinneapple as pp

    os.makedirs(os.path.dirname(path), exist_ok=True)
    return pp.viz.render_headless(sc, path, size=size, samples=samples, background="dark", floor=floor, view=view,
                                  field=field, field_range=field_range, cmap=cmap, lines=lines,
                                  colorbar_on=False)
