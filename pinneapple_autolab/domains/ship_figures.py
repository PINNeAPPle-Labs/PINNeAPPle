"""The figures and the three-dimensional scene of a hull case: what the resistance number looks like, not just what
it is.

These are the pictures a towing-tank result is read from -- the pressure on the hull, the skin friction beside it, the
wave pattern the hull leaves behind and the resistance history that says whether the run had settled -- and they are
the same pictures whether the fields came from the reference VOF case or from the double-body screening case. The
scene is the library's studio scene, so the dashboard's 3-D tab, the browser viewer and Blender all open the same
file.

    from pinneapple_autolab.domains import ship_figures as sf
    sf.skin(meta["hull_points"], meta["hull_cp"], "out/cp.png", hull=hull, label="Cp")
    scene = sf.scene(meta["hull_points"], meta["hull_cp"], meta["hull_cf"], wave=meta, hull=hull)
"""
from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

__all__ = ["skin", "wave_map", "history", "components", "scene", "surface_mesh"]


def _ax(figsize: tuple[float, float] = (7.2, 3.6)):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=figsize, constrained_layout=True)
    return fig, axes


def _save(fig, path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return path


def skin(V: np.ndarray, values: np.ndarray, path: str, *, label: str = "Cp", hull=None,
         title: str | None = None, diverge: bool = True) -> str:
    """The hull skin, side elevation and plan view, coloured by ``values`` (pressure or skin friction).

    The template carries both sides, so the two panels are the two ways a towing tank looks at a hull: from the side
    (the pressure along the waterline and the bow) and from above (the plan, mirrored at the centreline)."""
    V = np.asarray(V, float)
    v = np.asarray(values, float)
    fig, (a0, a1) = _ax()
    vmax = float(np.nanpercentile(np.abs(v), 99)) if diverge else float(np.nanpercentile(v, 99))
    vmax = vmax if vmax > 0 else 1.0
    kw = dict(s=9, c=v, cmap="RdBu_r" if diverge else "viridis", edgecolors="none")
    if diverge:
        kw.update(vmin=-vmax, vmax=vmax)
    else:
        kw.update(vmin=float(np.nanmin(v)), vmax=vmax)
    s = a0.scatter(V[:, 0], V[:, 2], **kw)
    a0.axhline(0.0, color="0.55", lw=0.8, ls="--")
    a0.set_xlabel("x [m]")
    a0.set_ylabel("z [m]")
    a0.set_title("side elevation, waterline dashed")
    a0.set_aspect("equal")
    a1.scatter(V[:, 0], V[:, 1], **kw)
    a1.set_xlabel("x [m]")
    a1.set_ylabel("y [m]")
    a1.set_title("plan view")
    a1.set_aspect("equal")
    fig.colorbar(s, ax=list((a0, a1)), shrink=0.9, label=label)
    if title:
        fig.suptitle(title, fontsize=11)
    return _save(fig, path)


def wave_map(x: np.ndarray, y: np.ndarray, h: np.ndarray, path: str, hull=None, title: str | None = None) -> str:
    """The free-surface elevation on the sampling grid, with the hull's waterline drawn on top.

    This is the picture the VOF route exists for: the wave the hull raises, which the double-body route replaces by its
    mirror image and therefore cannot show."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x, y, h = np.asarray(x, float), np.asarray(y, float), np.asarray(h, float)
    nx = len(np.unique(np.round(x, 9)))
    ny = len(np.unique(np.round(y, 9)))
    if h.size != nx * ny:
        raise ValueError(f"the elevation grid {h.size} does not match {nx} x {ny} points")
    H = h.reshape(nx, ny)
    fig, ax = plt.subplots(figsize=(8.0, 3.4), constrained_layout=True)
    lim = float(np.nanpercentile(np.abs(H), 99)) or 1.0
    cs = ax.contourf(x.reshape(nx, ny), y.reshape(nx, ny), H, levels=40, cmap="RdBu_r", vmin=-lim, vmax=lim)
    fig.colorbar(cs, ax=ax, label="elevation η [m]")
    if hull is not None:
        sy = np.linspace(-1.0, 1.0, 121)
        half = np.abs(hull.half_breadth(sy, 0.0))      # the waterline, eta = 0
        ax.fill_between(hull.L / 2 * sy, -half, half, color="0.25", alpha=0.85, lw=0)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal")
    ax.set_title(title or "free-surface elevation")
    return _save(fig, path)


def history(history: Sequence[Mapping[str, Any]], path: str, *, title: str | None = None,
            settled_max: float = 0.05) -> str:
    """Total, pressure and friction resistance against time, with the relative spread of the last third in the title.

    A number from a run that is still swinging is not a number: this is the figure that shows it."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.array([h["t"] for h in history], float)
    fig, ax = plt.subplots(figsize=(7.2, 3.2), constrained_layout=True)
    for key, lab, c in (("Rt", "total", "#0b6"), ("R_pressure", "pressure", "#16c"), ("R_viscous", "friction", "#c61")):
        if all(key in h for h in history):
            ax.plot(t, [h[key] for h in history], lw=1.6, label=lab, color=c)
    ax.axhline(0.0, color="0.6", lw=0.8)
    third = t[-1] - (t[-1] - t[0]) / 3.0
    ax.axvspan(third, t[-1], color="0.85", alpha=0.5, label="last third")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("resistance [N]")
    ax.legend(fontsize=8, ncols=4, loc="upper left")
    tail = [h["Rt"] for h in history[len(history) // 3 * 2:]] or [0.0]
    mean = float(np.mean(tail)) or 1.0
    spread = (max(tail) - min(tail)) / abs(mean)
    ax.set_title(f"{title or 'resistance history'} -- spread of the last third {spread:.0%} "
                 f"({'settled' if spread <= settled_max else 'NOT settled'})", fontsize=10)
    return _save(fig, path)


def components(r: Mapping[str, float], path: str, *, title: str | None = None) -> str:
    """The breakdown of the resistance into its pressure and friction parts, which is what the two routes disagree
    about: the double body has no wave part, so its ``Rt`` is the viscous part alone."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.4, 3.0), constrained_layout=True)
    names = ["pressure\n(form + wave)", "friction", "total"]
    vals = [float(r.get("R_pressure", np.nan)), float(r.get("R_viscous", np.nan)), float(r.get("Rt", np.nan))]
    ax.bar(names, vals, color=["#16c", "#c61", "#0b6"])
    for i, v in enumerate(vals):
        ax.annotate(f"{v:.1f} N", (i, v), ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
    ax.axhline(0.0, color="0.6", lw=0.8)
    ax.set_ylabel("resistance [N]")
    ax.set_title(title or "resistance components", fontsize=10)
    return _save(fig, path)


def surface_mesh(hull, n_stations: int = 81, n_sections: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """The hull as a triangulated surface (the same closed surface the case's STL comes from)."""
    return hull.surface(n_stations, n_sections)


def scene(points: np.ndarray, cp: np.ndarray, cf: np.ndarray, *, wave: Mapping[str, Any] | None = None,
          hull=None, title: str = "Hull resistance", wave_scale: float = 3.0):
    """A studio :class:`~pinneapple_tools.visualization.studio.scene.Scene`: the hull with its pressure and friction
    fields, and -- when the case has a free surface -- the wave pattern as a second surface.

    ``wave`` is a mapping with ``wave_x``, ``wave_y`` and ``wave`` (the elevation) from a VOF read-back; the elevations
    are exaggerated by ``wave_scale`` because a 2 cm wave on a 3 m hull is invisible at true scale."""
    from pinneapple_tools.visualization.studio.scene import Scene, Surface

    if hull is None:
        raise ValueError("scene() needs the hull to build its surface")
    V, F = surface_mesh(hull)
    sc = Scene([Surface("hull", V, F, "paint")], title=title)
    # the hull fields go on the hull only: mapping them over every surface would paint the water with hull pressure
    sc.map_field("cp", np.asarray(points, float), np.asarray(cp, float), surfaces=("hull",),
                 label="Pressure coefficient Cp")
    sc.map_field("cf", np.asarray(points, float), np.asarray(cf, float), surfaces=("hull",),
                 label="Skin friction coefficient Cf")
    if wave is not None and "wave" in wave and "wave_x" in wave:
        x = np.asarray(wave["wave_x"], float)
        y = np.asarray(wave["wave_y"], float)
        eta = np.asarray(wave["wave"], float)
        nx, ny = len(np.unique(np.round(x, 9))), len(np.unique(np.round(y, 9)))
        if eta.size == nx * ny:
            X, Y = x.reshape(nx, ny), y.reshape(nx, ny)
            Vw = np.c_[X.ravel(), Y.ravel(), (eta * wave_scale).ravel()]
            i, j = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), indexing="ij")
            a = (i * ny + j).ravel()
            b, c, d = a + 1, a + ny, a + ny + 1
            Fw = np.concatenate([np.c_[a, b, d], np.c_[a, d, c]], axis=0)
            # the elevation is known per vertex already, so it goes in directly; NaN is "no interface in that column"
            # (dry, or out of the wetted region) and is drawn as the still waterline rather than as a hole
            field = np.nan_to_num(eta * wave_scale, nan=0.0)
            sc.surfaces.append(Surface("free surface", Vw, Fw, "water" if _has_material("water") else "glass",
                                       fields={"wave": field}))
            sc.labels["wave"] = f"Free-surface elevation x{wave_scale:g}"
    return sc


def _has_material(name: str) -> bool:
    from pinneapple_tools.visualization.studio.scene import MATERIALS
    return name in MATERIALS
