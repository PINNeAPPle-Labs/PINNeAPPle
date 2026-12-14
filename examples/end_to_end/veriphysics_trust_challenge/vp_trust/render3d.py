"""The three-dimensional stills, rendered from the fields the checks measured.

The scene content is the same one :mod:`vp_trust.viz3d` assembles (the body with its skin pressure, the streamlines
integrated through the predicted velocity, the wake plane) -- what changes here is the renderer. ``viz3d`` hands the
scene to the house Blender stage, which is the right tool for a product shot of a part; for a field painted on a
surface it needs the colour attribute to survive the glTF round trip, and on this machine it does not (the mesh
carries the ``_CP`` attribute through export and import, and the still comes back with the default paint). Rather than
ship a picture that shows nothing, the stills are drawn with VTK, off screen, from the same arrays:

* every colour is computed here, from the field, with an explicit range written on the bar;
* the camera is a fixed position reused for every model, so A and B are the same picture of two answers;
* the streamlines are integrated through the *predicted* velocity -- a steady field, so they are trajectories of a
  steady solution and the caption says so.

Nothing in this module invents data: it reads a :class:`~vp_trust.checks.FieldCase` and draws it.
"""
from __future__ import annotations

import os

import numpy as np

from . import volume
from .checks import FieldCase

__all__ = ["body", "flow", "wake", "error_map", "CAMERA"]

#: The camera every still uses: behind the left shoulder, slightly above the roof, looking at the middle of the body.
CAMERA = {
    "position": (2.55, -1.95, 0.92),
    "focal_point": (0.95, 0.02, 0.20),
    "viewup": (0.0, 0.0, 1.0),
}

BG = "#0d1117"
PAPER = "#e8edf3"


def _plotter(size: tuple[int, int], title: str = ""):
    import pyvista as pv

    pv.OFF_SCREEN = True
    pl = pv.Plotter(off_screen=True, window_size=size, lighting="three lights")
    pl.renderer.camera.zoom(1.15)
    pl.set_background(BG)
    pl.camera_position = [CAMERA["position"], CAMERA["focal_point"], CAMERA["viewup"]]
    if title:
        pl.add_text(title, position="upper_left", font_size=11, color=PAPER, font="arial")
    return pl


def _bar(pl, title: str, fmt: str = "%.2f") -> None:
    pl.add_scalar_bar(title=title, interactive=False, vertical=True, height=0.55, width=0.035,
                      position_x=0.90, position_y=0.20, title_font_size=13, label_font_size=11,
                      color=PAPER, fmt=fmt, fill=False, outline=False)


def _body_mesh(field: FieldCase):
    import pyvista as pv

    from .viz3d import _body

    V, F, jj = _body(field.params)
    faces = np.hstack([np.full((len(F), 1), 3), F]).astype(np.int64)
    mesh = pv.PolyData(np.asarray(V, float), faces.ravel())
    if field.cp is not None:
        mesh["Cp"] = np.asarray(field.cp, float)[jj]
    return mesh


def _add_body(pl, field: FieldCase, *, cp: bool = True, opacity: float = 1.0, clim=(-1.2, 1.0)):
    mesh = _body_mesh(field)
    if cp and "Cp" in mesh.array_names:
        pl.add_mesh(mesh, scalars="Cp", cmap="coolwarm", clim=clim, smooth_shading=True, opacity=opacity,
                    scalar_bar_args=None, show_scalar_bar=False, specular=0.18, specular_power=28,
                    nan_color="#3a3f47")
    else:
        pl.add_mesh(mesh, color="#aeb8c4", smooth_shading=True, opacity=opacity, specular=0.25, specular_power=30)


def _ground(pl, long: float = 4.6) -> None:
    import pyvista as pv

    pl.add_mesh(pv.Plane(center=(1.0, 0.0, -0.001), direction=(0, 0, 1), i_size=long, j_size=3.2),
                color="#161d29", opacity=0.95, show_edges=False, specular=0.3, specular_power=40)


def body(field: FieldCase, path: str, *, size=(1600, 900), title: str = "", clim=(-1.2, 1.0)) -> str:
    """The body with its predicted skin pressure coefficient."""
    pl = _plotter(size, title)
    _ground(pl)
    _add_body(pl, field, clim=clim)
    _bar(pl, "Cp (-)", "%.1f")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pl.screenshot(path)
    pl.close()
    return path


def _flow_grid(field: FieldCase):
    import pyvista as pv

    lat = volume.lattice()
    ys, g = volume.full_vector(lat, field.U)
    grid = pv.StructuredGrid()
    X, Y, Z = np.meshgrid(lat.xs, ys, lat.zs, indexing="ij")
    grid.points = np.c_[X.ravel(order="F"), Y.ravel(order="F"), Z.ravel(order="F")]
    grid.dimensions = (len(lat.xs), len(ys), len(lat.zs))
    vel = np.stack([g[..., 0].ravel(order="F"), g[..., 1].ravel(order="F"), g[..., 2].ravel(order="F")], axis=-1)
    grid["U"] = vel
    grid["speed"] = np.linalg.norm(vel, axis=1)
    return grid


def flow(field: FieldCase, path: str, *, size=(1600, 900), title: str = "", n_points: int = 28,
         speed_range: tuple[float, float] | None = None) -> str:
    """Streamlines through the predicted velocity, coloured by speed, over a translucent body.

    The caption is not decoration: the lines are trajectories of a *steady* solution, not a time series, and the
    label says so because a particle animation on a steady field would be a claim the data does not make.
    """
    import pyvista as pv

    grid = _flow_grid(field)
    lines = grid.streamlines(vectors="U", source_center=(-0.44, 0.0, 0.30), source_radius=0.42,
                             n_points=n_points, max_length=4.0, terminal_speed=1e-4,
                             integration_direction="forward")
    sp = np.linalg.norm(np.asarray(lines["U"], float), axis=1) if "U" in lines.array_names else None
    if sp is not None:
        lines["speed"] = sp
    pl = _plotter(size, title)
    _ground(pl)
    _add_body(pl, field, cp=False, opacity=0.92)
    lo, hi = speed_range or (float(np.nanpercentile(sp, 2)), float(np.nanpercentile(sp, 99))) if sp is not None \
        else (0.0, float(field.params.get("speed", 1.0)))
    lat = volume.lattice()
    box = pv.Box(bounds=(float(lat.xs[0]), float(lat.xs[-1]), float(-lat.ys[-1]), float(lat.ys[-1]),
                         float(lat.zs[0]), float(lat.zs[-1])))
    lines = lines.clip_box(box, invert=False)
    tube = lines.tube(radius=0.0055, n_sides=6)
    pl.add_mesh(tube, scalars="speed", cmap="turbo", clim=(lo, hi), smooth_shading=True, show_scalar_bar=False)
    pl.add_text("steady streamlines |U| (m/s)", position="lower_left", font_size=10, color=PAPER, font="arial")
    _bar(pl, "|U| (m/s)", "%.0f")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pl.screenshot(path)
    pl.close()
    return path


def _quad_plane(points_a: np.ndarray, points_b: np.ndarray, values: np.ndarray, name: str):
    """A flat quad mesh from two coordinate arrays and the scalar on each point.

    ``StructuredGrid`` with a degenerate dimension renders as disconnected triangles in this VTK build, which looks
    like a corrupted field -- so the quads are built explicitly, which is also what makes the scalar mapping exact.
    """
    import pyvista as pv

    na, nb = len(points_a), len(points_b)
    pts = np.empty((na * nb, 3), float)
    for i, pa in enumerate(points_a):
        pts[i * nb:(i + 1) * nb] = np.column_stack([np.full(nb, pa[0]), np.full(nb, pa[1]), points_b])
    faces = []
    for i in range(na - 1):
        for k in range(nb - 1):
            a = i * nb + k
            faces.extend([4, a, a + nb, a + nb + 1, a + 1])
    mesh = pv.PolyData(pts, faces=np.asarray(faces, np.int64))
    mesh[name] = np.asarray(values, float).ravel()
    return mesh


def wake(field: FieldCase, path: str, *, size=(1600, 900), title: str = "", x: float = 1.25,
         scale: float | None = None) -> str:
    """Streamwise vorticity on the cross-flow plane behind the base: the two counter-rotating vortices."""
    lat = volume.lattice()
    om = volume.vorticity(lat, field.U)
    i = int(np.argmin(np.abs(lat.xs - x)))
    plane = np.asarray(om["wx"][i], float)                 # (ny_full, nz) on the mirrored lattice
    ys = np.asarray(om["ys"], float)
    ktop = int(np.searchsorted(lat.zs, 0.62))              # the wake lives below the roof: a full-height plane is
    zs = lat.zs[:ktop]                                     # 90 % empty and hides the vortices
    grid = _quad_plane(np.column_stack([np.full(len(ys), lat.xs[i]), ys]), zs, plane[:, :ktop], "wx")
    hi = float(scale or np.nanpercentile(np.abs(plane), 98) or 1.0)
    pl = _plotter(size, title)
    _ground(pl)
    _add_body(pl, field, cp=False, opacity=0.35)
    pl.add_mesh(grid, scalars="wx", cmap="coolwarm", clim=(-hi, hi), show_scalar_bar=False, opacity=0.92)
    pl.add_text("streamwise vorticity wx (1/s), x = 1.25 m", position="lower_left", font_size=10, color=PAPER,
                font="arial")
    _bar(pl, "wx (1/s)", "%.0f")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pl.screenshot(path)
    pl.close()
    return path


def error_map(pred: FieldCase, ref: FieldCase, path: str, *, size=(1600, 900), title: str = "",
              scale: float | None = None) -> str:
    """The speed error of a prediction against the reference, on the symmetry plane."""
    lat = volume.lattice()
    sp_p = np.asarray(volume.speed(pred.U), float).reshape(lat.shape)
    sp_r = np.asarray(volume.speed(ref.U), float).reshape(lat.shape)
    err = sp_p - sp_r
    j = 0                                               # the symmetry plane of the half lattice
    ktop = int(np.searchsorted(lat.zs, 0.62))
    plane = err[:, j, :ktop]
    grid = _quad_plane(np.column_stack([lat.xs, np.zeros(len(lat.xs))]), lat.zs[:ktop], plane, "du")
    hi = float(scale or np.nanpercentile(np.abs(plane), 98) or 1.0)
    pl = _plotter(size, title)
    pl.add_mesh(grid, scalars="du", cmap="coolwarm", clim=(-hi, hi), show_scalar_bar=False)
    _add_body(pl, ref, cp=False, opacity=0.6)
    pl.add_text("|U| prediction - reference (m/s) at y = 0", position="lower_left", font_size=10, color=PAPER,
                font="arial")
    _bar(pl, "dU (m/s)", "%.1f")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pl.screenshot(path)
    pl.close()
    return path


def available() -> bool:
    try:
        import pyvista  # noqa: F401
    except ImportError:
        return False
    return True
