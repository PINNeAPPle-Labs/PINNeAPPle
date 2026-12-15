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

Two decisions make the picture read:

* **a diverging map with a dark centre** (:data:`CMAP`). A skin pressure on an Ahmed body sits near zero over most of
  the surface; on a light-centred map that is a white box with two blue edges -- the numbers are right and the picture
  says nothing. With zero at a dark slate, the body is a dark object and only the places that carry pressure glow
  (rust for the stagnation side, brand blue for the suction side). The same map serves the vorticity plane, where the
  near-zero field between the two vortices then reads as background instead of as signal.
* **the legend is drawn afterwards**, in PIL, at film grade: the VTK scalar bar is legible in a figure and invisible
  in a 1080p frame, and the film needs one typographic voice across its figures and its stills.

Nothing in this module invents data: it reads a :class:`~vp_trust.checks.FieldCase` and draws it.
"""
from __future__ import annotations

import os

import numpy as np

from . import brand, volume
from .checks import FieldCase

__all__ = ["body", "flow", "wake", "error_map", "CAMERA", "CMAP", "SPEED_CMAP"]

#: The camera every still uses: behind the left shoulder, slightly above the roof, looking at the middle of the body.
CAMERA = {
    "position": (2.75, -2.05, 0.98),
    "focal_point": (1.10, 0.02, 0.22),
    "viewup": (0.0, 0.0, 1.0),
}

SIZE = (3000, 1688)
BG = brand.INK
PAPER = brand.TEXT
MUTED = brand.DIM
#: Metres the camera slides along its own right vector: the subject sits in the right two thirds of the frame and the
#: left third stays quiet, which is where the film sets its sentence. Measured, not guessed: with 0.70 the body's
#: bounding box is x = 0.41..0.81 of the frame, and the margin the legend needs starts at 0.90.
PAN = 0.70

def brand_cmap():
    """amber -> the ground -> teal: the two house accents of the CHORDIQ site, with the middle on the page's own black.

    Zero lands on the ground, so the field's baseline is the picture's background and only departures from it are
    colour — a pressure field that is mostly zero reads as the object, not as a white box.
    """
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(
        "vp_brand", ["#6b3c07", brand.AMBER, "#2a2318", brand.INK3, "#123430", brand.TEAL, brand.TEAL_BRIGHT])


def speed_cmap():
    """A sequential teal for a magnitude: one hue, dark to light, so speed never competes with the diverging fields."""
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(
        "vp_speed", ["#062a28", "#0d5a54", brand.TEAL, brand.TEAL_BRIGHT, "#d9fbf6"])


CMAP = brand_cmap()
SPEED_CMAP = speed_cmap()


def _font(size: int):
    return brand.pil_font(size, 600)


def _legend(path: str, title: str, lo: float, hi: float, cmap, fmt: str = "%.1f", caption: str = "",
            mid: float | None = None) -> None:
    """Draw the colour bar and the caption onto the still, after the render.

    The bar is placed in the right-hand margin the camera leaves empty and labelled with the numbers the range actually
    is; a bar without its numbers is decoration.
    """
    from PIL import Image, ImageDraw

    img = Image.open(path).convert("RGB")
    W, H = img.size
    d = ImageDraw.Draw(img, "RGBA")
    bar_w = int(W * 0.011)
    # the still is composed knowing the film zooms it: a few per cent of crop on each side must not take the bar or the
    # caption with it, so both live inside a margin the zoom cannot reach
    x0 = int(W * 0.905)
    y0, y1 = int(H * 0.40), int(H * 0.40) + int(H * 0.34)
    # a scrim behind the legend: the right margin is not always empty (a streamline, a plane edge), and a legend over a
    # coloured field is unreadable exactly where it matters
    d.rounded_rectangle((x0 - int(W * 0.055), y0 - int(H * 0.075), x0 + bar_w + int(W * 0.012), y1 + int(H * 0.028)),
                        radius=int(W * 0.006), fill=(7, 10, 14, 228))
    steps = 220
    for i in range(steps):                              # bottom-up, so the colour of each step is the value it shows
        t = 1.0 - i / (steps - 1)
        rgb = tuple(int(255 * c) for c in cmap(t)[:3])
        d.rectangle((x0, y1 - int((i + 1) * (y1 - y0) / steps), x0 + bar_w,
                     y1 - int(i * (y1 - y0) / steps)), fill=rgb)
    d.rectangle((x0, y0, x0 + bar_w, y1), outline=(60, 70, 84), width=max(1, W // 1500))
    fs = max(16, int(H * 0.021))
    f = _font(fs)
    d.text((x0 + bar_w, y0 - int(H * 0.052)), title, font=f, fill=PAPER, anchor="rs")
    for v in (hi, (lo + hi) / 2 if mid is None else mid, lo):
        y = y1 - int((v - lo) / (hi - lo) * (y1 - y0)) if hi != lo else (y0 + y1) // 2
        d.line((x0 - int(W * 0.006), y, x0, y), fill=(120, 132, 148), width=max(1, W // 1800))
        d.text((x0 - int(W * 0.010), y), fmt % v, font=f, fill=MUTED, anchor="rm")
    if caption:
        d.text((int(W * 0.055), int(H * 0.935)), caption, font=_font(max(15, int(H * 0.019))), fill=MUTED)
    img.save(path)


def _set_camera(pl, position, focal_point, viewup, pan: float = PAN) -> None:
    """Point the camera, slid sideways along its own right vector by ``pan`` metres.

    Sliding the camera keeps the object's shape and its shading and only moves it in the frame. The stills are
    composed for the film: the subject lives in the right two thirds and the left third is quiet ground, which is
    where a sentence goes.
    """
    pos = np.asarray(position, float)
    foc = np.asarray(focal_point, float)
    up = np.asarray(viewup, float)
    if pan:
        r = np.cross(foc - pos, up)
        r = r / max(float(np.linalg.norm(r)), 1e-9)
        pos, foc = pos - r * pan, foc - r * pan
    pl.camera_position = [tuple(pos), tuple(foc), tuple(up)]


def _plotter(size: tuple[int, int], pan: float = PAN):
    """The plotter every still starts from."""
    import pyvista as pv

    pv.OFF_SCREEN = True
    pl = pv.Plotter(off_screen=True, window_size=size, lighting="three lights")
    pl.set_background(BG)
    _set_camera(pl, CAMERA["position"], CAMERA["focal_point"], CAMERA["viewup"], pan=pan)
    return pl


def _finish(pl, path: str, *, zoom: float = 1.08, ssao: float = 0.9) -> None:
    import pyvista as pv

    pl.camera.zoom(zoom)
    pl.add_light(pv.Light(position=(2.6, -3.4, 4.6), light_type="scene light", intensity=0.95))
    pl.add_light(pv.Light(position=(-2.2, 2.4, 1.6), light_type="scene light", intensity=0.30, color="#5a8fc0"))
    pl.enable_ssao(radius=ssao, bias=0.02, kernel_size=128)
    pl.enable_anti_aliasing("ssaa")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pl.screenshot(path)
    pl.close()


def _body_mesh(field: FieldCase):
    import pyvista as pv

    from .viz3d import _body

    V, F, jj = _body(field.params)
    faces = np.hstack([np.full((len(F), 1), 3), F]).astype(np.int64)
    mesh = pv.PolyData(np.asarray(V, float), faces.ravel())
    if field.cp is not None:
        mesh["Cp"] = np.asarray(field.cp, float)[jj]
    return mesh


def _add_body(pl, field: FieldCase, *, cp: bool = True, opacity: float = 1.0, clim=(-1.3, 0.9)) -> None:
    mesh = _body_mesh(field)
    if cp and "Cp" in mesh.array_names:
        pl.add_mesh(mesh, scalars="Cp", cmap=CMAP, clim=clim, smooth_shading=True, opacity=opacity,
                    show_scalar_bar=False, ambient=0.30, diffuse=0.75, specular=0.60, specular_power=48)
    else:
        pl.add_mesh(mesh, color="#2b333f", smooth_shading=True, opacity=opacity, show_scalar_bar=False,
                    ambient=0.26, diffuse=0.78, specular=0.45, specular_power=40)


def body(field: FieldCase, path: str, *, size=SIZE, title: str = "", clim=(-1.3, 0.9)) -> str:
    """The body with its predicted skin pressure coefficient."""
    pl = _plotter(size)
    _add_body(pl, field, clim=clim)
    _finish(pl, path)
    _legend(path, "Cp (-)", clim[0], clim[1], CMAP, "%.1f", f"{title} skin pressure coefficient".strip())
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
    # a prediction is a reconstruction of the fluid, not of the body: the model has values inside the solid, and a
    # streamline integrated through them leaves the object it is supposed to go around. The mask belongs to the design,
    # so it is the one the checks use.
    inside = np.asarray(field.inside, bool)
    if inside.shape == (len(vel),):
        vel[inside] = 0.0
    grid["U"] = vel
    grid["speed"] = np.linalg.norm(vel, axis=1)
    return grid


def flow(field: FieldCase, path: str, *, size=SIZE, title: str = "", n_points: int = 14,
         speed_range: tuple[float, float] | None = None) -> str:
    """Streamlines through the predicted velocity, coloured by speed, over the body.

    The caption is not decoration: the lines are trajectories of a *steady* solution, not a time series, and the label
    says so because a particle animation on a steady field would be a claim the data does not make.
    """
    import pyvista as pv

    grid = _flow_grid(field)
    # a rake, but not a comb: the seeds are spread along the line and jittered by a fixed amount, so the bundle reads
    # as a flow rather than as a screenshot of a seed line (the jitter is seeded, so the frame is reproducible)
    rng = np.random.default_rng(7)
    n = max(4, n_points)
    tt = np.linspace(0.0, 1.0, n)
    p0 = np.array([-0.40, -0.20, 0.03])
    p1 = np.array([-0.40, 0.20, 0.60])
    seeds = p0 + tt[:, None] * (p1 - p0)
    seeds += rng.normal(0.0, 0.012, seeds.shape)
    src = pv.PolyData(seeds)
    lines = grid.streamlines_from_source(src, vectors="U", max_length=6.0, terminal_speed=1e-4,
                                         integration_direction="forward")
    sp = np.linalg.norm(np.asarray(lines["U"], float), axis=1) if "U" in lines.array_names else None
    if sp is not None:
        lines["speed"] = sp
    lat = volume.lattice()
    box = pv.Box(bounds=(float(lat.xs[0]), float(lat.xs[-1]), float(-lat.ys[-1]), float(lat.ys[-1]),
                         float(lat.zs[0]), float(lat.zs[-1])))
    lines = lines.clip_box(box, invert=False)
    if sp is not None:
        lines["speed"] = np.linalg.norm(np.asarray(lines["U"], float), axis=1)
        sp = np.asarray(lines["speed"], float)
    u_inf = float(field.params.get("speed", 1.0))
    lo, hi = speed_range or ((float(np.nanpercentile(sp, 3)), float(np.nanpercentile(sp, 99))) if sp is not None
                             else (0.4 * u_inf, u_inf))
    pl = _plotter(size)
    _add_body(pl, field, cp=True)
    pl.add_mesh(lines.tube(radius=0.0048, n_sides=8), scalars="speed", cmap=SPEED_CMAP, clim=(lo, hi),
                smooth_shading=True, show_scalar_bar=False, ambient=0.5, diffuse=0.6)
    _finish(pl, path)
    _legend(path, "|U| (m/s)", lo, hi, SPEED_CMAP, "%.0f",
            f"{title} steady streamlines of the predicted field".strip())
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


def wake(field: FieldCase, path: str, *, size=SIZE, title: str = "", x: float = 1.22,
         scale: float | None = None) -> str:
    """Streamwise vorticity on the cross-flow plane behind the base: the two counter-rotating vortices."""
    lat = volume.lattice()
    om = volume.vorticity(lat, field.U)
    i = int(np.argmin(np.abs(lat.xs - x)))
    ys = np.asarray(om["ys"], float)
    # a full-height plane is mostly still air: crop to the wake, where the two vortices actually are
    j0 = int(np.searchsorted(-ys, -0.22))
    j1 = int(np.searchsorted(ys, 0.22))
    ktop = int(np.searchsorted(lat.zs, 0.46))
    plane = np.asarray(om["wx"][i], float)[j0:j1, :ktop]
    grid = _quad_plane(np.column_stack([np.full(len(ys[j0:j1]), lat.xs[i]), ys[j0:j1]]), lat.zs[:ktop], plane, "wx")
    hi = float(scale or np.nanpercentile(np.abs(plane), 99) or 1.0)
    pl = _plotter(size)
    # the wake plane is the subject on its own: no sideways slide, the vortices sit where the camera looks
    _set_camera(pl, (2.30, -0.95, 0.58), (1.24, 0.0, 0.20), (0.0, 0.0, 1.0), pan=0.0)
    _add_body(pl, field, cp=False, opacity=0.7)
    pl.add_mesh(grid, scalars="wx", cmap=CMAP, clim=(-hi, hi), show_scalar_bar=False, opacity=0.99,
                ambient=0.55, diffuse=0.55)
    _finish(pl, path, zoom=1.0, ssao=0.6)
    _legend(path, "wx (1/s)", -hi, hi, CMAP, "%.0f",
            f"{title} streamwise vorticity {x:.2f} m behind the body".strip())
    return path


def error_map(pred: FieldCase, ref: FieldCase, path: str, *, size=SIZE, title: str = "",
              scale: float | None = None) -> str:
    """The speed error of a prediction against the reference, on the symmetry plane."""
    lat = volume.lattice()
    sp_p = np.asarray(volume.speed(pred.U), float).reshape(lat.shape)
    sp_r = np.asarray(volume.speed(ref.U), float).reshape(lat.shape)
    err = sp_p - sp_r
    j = 0                                               # the symmetry plane of the half lattice
    ktop = int(np.searchsorted(lat.zs, 0.62))
    i1 = int(np.searchsorted(lat.xs, 1.95))             # the error lives around the body and the near wake; the far
    plane = err[:i1, j, :ktop]                          # field is flat and would take two thirds of the frame
    grid = _quad_plane(np.column_stack([lat.xs[:i1], np.zeros(i1)]), lat.zs[:ktop], plane, "du")
    hi = float(scale or np.nanpercentile(np.abs(plane), 98) or 1.0)
    pl = _plotter(size)
    pl.add_mesh(grid, scalars="du", cmap=CMAP, clim=(-hi, hi), show_scalar_bar=False, opacity=0.99,
                ambient=0.5, diffuse=0.55)
    _add_body(pl, ref, cp=False, opacity=0.55)
    _finish(pl, path, zoom=1.02)
    _legend(path, "dU (m/s)", -hi, hi, CMAP, "%.1f",
            f"{title} speed against the reference, symmetry plane".strip())
    return path


def available() -> bool:
    try:
        import pyvista  # noqa: F401
    except ImportError:
        return False
    return True
