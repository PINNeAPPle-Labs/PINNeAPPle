"""
2-D / 3-D scalar and vector field plots — CFD style.

Typical usage
-------------
from pinneapple_tools.visualization.fields import plot_scalar, plot_vectors, plot_streamlines

plot_scalar(xc, yc, pressure, title="Pressure [Pa]", cmap="coolwarm")
plot_vectors(xc, yc, ux, uy, title="Velocity field")
plot_streamlines(xc, yc, ux, uy)
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import ArrayLike

from .style import (
    DEFAULT_CMAP,
    colorbar,
    field_cmap,
    get_cmap,
    label,
    make_figure,
    make_panel_figure,
    panel_letters,
    source_note,
)


def _to_np(t):
    try:
        return t.detach().cpu().numpy()
    except AttributeError:
        return np.asarray(t)


# ---------------------------------------------------------------------------
# Scalar field
# ---------------------------------------------------------------------------

def plot_scalar(
    x: ArrayLike,
    y: ArrayLike,
    field: ArrayLike,
    *,
    title: str = "Scalar field",
    label: str = "",
    cmap: str = DEFAULT_CMAP,
    n_levels: int = 64,
    show_contour_lines: bool = True,
    n_lines: int = 12,
    axes: Axes | None = None,
    figsize: tuple[int, int] = (8, 6),
    vmin: float | None = None,
    vmax: float | None = None,
    show: bool = False,
) -> Figure:
    """
    Filled contour plot of a 2-D scalar field.

    x, y    : 1-D or 2-D arrays of coordinates
    field   : matching array of scalar values
    """
    x_ = _to_np(x).ravel()
    y_ = _to_np(y).ravel()
    f_ = _to_np(field).ravel()

    if axes is None:
        fig, ax = make_figure(figsize=figsize)
    else:
        ax = axes
        fig = ax.get_figure()

    cm = get_cmap(cmap)
    vmin_ = vmin if vmin is not None else f_.min()
    vmax_ = vmax if vmax is not None else f_.max()

    # Structured grid path (faster)
    if x_.shape == y_.shape == f_.shape:
        nx = len(np.unique(np.round(x_, 10)))
        ny = len(np.unique(np.round(y_, 10)))
        if nx * ny == len(x_):
            X = x_.reshape(nx, ny)
            Y = y_.reshape(nx, ny)
            F = f_.reshape(nx, ny)
            cf = ax.contourf(X, Y, F, levels=n_levels, cmap=cm, vmin=vmin_, vmax=vmax_)
            if show_contour_lines:
                ax.contour(X, Y, F, levels=n_lines, colors="white", linewidths=0.4, alpha=0.5)
        else:
            triang = mtri.Triangulation(x_, y_)
            cf = ax.tricontourf(triang, f_, levels=n_levels, cmap=cm, vmin=vmin_, vmax=vmax_)
            if show_contour_lines:
                ax.tricontour(triang, f_, levels=n_lines, colors="white", linewidths=0.4, alpha=0.5)
    else:
        triang = mtri.Triangulation(x_, y_)
        cf = ax.tricontourf(triang, f_, levels=n_levels, cmap=cm, vmin=vmin_, vmax=vmax_)

    cbar = fig.colorbar(cf, ax=ax, pad=0.02)
    cbar.set_label(label or title, fontsize=9)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True, alpha=0.2)

    if show:
        plt.show()
    return fig


def plot_scalar_3d(
    x: ArrayLike,
    y: ArrayLike,
    z: ArrayLike,
    field: ArrayLike,
    *,
    slice_axis: str = "z",
    slice_val: float | None = None,
    title: str = "Scalar field (3-D slice)",
    cmap: str = DEFAULT_CMAP,
    show: bool = False,
) -> Figure:
    """Plot a 2-D slice of a 3-D scalar field."""
    x_ = _to_np(x).ravel()
    y_ = _to_np(y).ravel()
    z_ = _to_np(z).ravel()
    f_ = _to_np(field).ravel()

    ax_map = {"x": x_, "y": y_, "z": z_}
    slice_coords = ax_map[slice_axis]
    sv = slice_val if slice_val is not None else np.median(slice_coords)
    tol = (slice_coords.max() - slice_coords.min()) / 20.0
    mask = np.abs(slice_coords - sv) < tol

    remaining = {"x": x_, "y": y_, "z": z_}
    remaining.pop(slice_axis)
    (a_name, a_vals), (b_name, b_vals) = list(remaining.items())

    fig, ax = make_figure()
    triang = mtri.Triangulation(a_vals[mask], b_vals[mask])
    cf = ax.tricontourf(triang, f_[mask], levels=64, cmap=get_cmap(cmap))
    fig.colorbar(cf, ax=ax)
    ax.set_xlabel(a_name)
    ax.set_ylabel(b_name)
    ax.set_title(f"{title}  |  {slice_axis}={sv:.3g}")
    if show:
        plt.show()
    return fig


# ---------------------------------------------------------------------------
# Vector field
# ---------------------------------------------------------------------------

def plot_vectors(
    x: ArrayLike,
    y: ArrayLike,
    u: ArrayLike,
    v: ArrayLike,
    *,
    title: str = "Vector field",
    scale: float | None = None,
    density: int = 20,
    color_by_mag: bool = True,
    cmap: str = "rainbow",
    background_field: ArrayLike | None = None,
    bg_cmap: str = "coolwarm",
    bg_label: str = "",
    axes: Axes | None = None,
    figsize: tuple[int, int] = (8, 6),
    show: bool = False,
) -> Figure:
    """
    Quiver plot with optional background scalar field.

    density : approximate number of arrows along each axis
    """
    x_ = _to_np(x).ravel()
    y_ = _to_np(y).ravel()
    u_ = _to_np(u).ravel()
    v_ = _to_np(v).ravel()

    if axes is None:
        fig, ax = make_figure(figsize=figsize)
    else:
        ax = axes
        fig = ax.get_figure()

    if background_field is not None:
        bg_ = _to_np(background_field).ravel()
        triang = mtri.Triangulation(x_, y_)
        cf = ax.tricontourf(triang, bg_, levels=64, cmap=get_cmap(bg_cmap), alpha=0.85)
        cbar = fig.colorbar(cf, ax=ax, pad=0.02)
        cbar.set_label(bg_label, fontsize=9)

    # Subsample
    n = len(x_)
    step = max(1, n // (density * density))
    idx = np.arange(0, n, step)

    mag = np.sqrt(u_[idx] ** 2 + v_[idx] ** 2)
    cm = get_cmap(cmap) if color_by_mag else None
    qv = ax.quiver(
        x_[idx], y_[idx], u_[idx], v_[idx],
        mag if color_by_mag else None,
        cmap=cm,
        scale=scale,
        alpha=0.9,
    )
    if color_by_mag:
        fig.colorbar(qv, ax=ax, label="|v|")

    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    if show:
        plt.show()
    return fig


# ---------------------------------------------------------------------------
# Streamlines
# ---------------------------------------------------------------------------

def plot_streamlines(
    x: ArrayLike,
    y: ArrayLike,
    u: ArrayLike,
    v: ArrayLike,
    *,
    title: str = "Streamlines",
    density: float = 1.5,
    color_by_mag: bool = True,
    cmap: str = "plasma",
    linewidth_scale: float = 1.5,
    background_field: ArrayLike | None = None,
    bg_cmap: str = "coolwarm",
    axes: Axes | None = None,
    figsize: tuple[int, int] = (8, 6),
    show: bool = False,
) -> Figure:
    """
    Streamline plot (requires structured or interpolated regular grid).
    Handles scattered points by interpolating onto a regular grid.
    """
    import scipy.interpolate as si

    x_ = _to_np(x).ravel()
    y_ = _to_np(y).ravel()
    u_ = _to_np(u).ravel()
    v_ = _to_np(v).ravel()

    if axes is None:
        fig, ax = make_figure(figsize=figsize)
    else:
        ax = axes
        fig = ax.get_figure()

    # Interpolate onto regular grid
    nx_g = ny_g = 80
    xi = np.linspace(x_.min(), x_.max(), nx_g)
    yi = np.linspace(y_.min(), y_.max(), ny_g)
    Xi, Yi = np.meshgrid(xi, yi, indexing="ij")
    pts = np.column_stack([x_, y_])
    Ui = si.griddata(pts, u_, (Xi, Yi), method="linear", fill_value=0.0)
    Vi = si.griddata(pts, v_, (Xi, Yi), method="linear", fill_value=0.0)
    mag = np.sqrt(Ui ** 2 + Vi ** 2)

    if background_field is not None:
        bg_ = _to_np(background_field).ravel()
        BG = si.griddata(pts, bg_, (Xi, Yi), method="linear")
        cf = ax.contourf(Xi, Yi, BG, levels=64, cmap=get_cmap(bg_cmap), alpha=0.7)
        fig.colorbar(cf, ax=ax, pad=0.02)

    lw = linewidth_scale * mag / (mag.max() + 1e-10) + 0.4
    strm = ax.streamplot(
        xi, yi, Ui.T, Vi.T,
        color=mag.T if color_by_mag else "white",
        cmap=get_cmap(cmap) if color_by_mag else None,
        linewidth=lw.T,
        density=density,
        arrowsize=1.2,
    )
    if color_by_mag:
        fig.colorbar(strm.lines, ax=ax, label="|v|")

    ax.set_xlim(x_.min(), x_.max())
    ax.set_ylim(y_.min(), y_.max())
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    if show:
        plt.show()
    return fig


# ---------------------------------------------------------------------------
# Multi-panel field comparison
# ---------------------------------------------------------------------------

def compare_fields(
    x: ArrayLike,
    y: ArrayLike,
    fields: Sequence[tuple[str, ArrayLike]],
    *,
    cmap: str = DEFAULT_CMAP,
    n_cols: int = 3,
    figsize_per_panel: tuple[int, int] = (5, 4),
    suptitle: str = "",
    show: bool = False,
) -> Figure:
    """
    Side-by-side contour comparison of several fields.

    fields : list of (label, array) pairs
    """
    n = len(fields)
    n_cols = min(n_cols, n)
    n_rows = (n + n_cols - 1) // n_cols
    fw = figsize_per_panel[0] * n_cols
    fh = figsize_per_panel[1] * n_rows
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fw, fh))
    axes = np.array(axes).ravel()

    for i, (name, field) in enumerate(fields):
        plot_scalar(x, y, field, title=name, cmap=cmap, axes=axes[i], label=name)

    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    if suptitle:
        fig.suptitle(suptitle, fontsize=13, y=1.01)
    fig.tight_layout()

    if show:
        plt.show()
    return fig


# ---------------------------------------------------------------------------
# Residual / error map
# ---------------------------------------------------------------------------

def plot_error(
    x: ArrayLike,
    y: ArrayLike,
    pred: ArrayLike,
    ref: ArrayLike,
    *,
    relative: bool = True,
    title: str = "Prediction error",
    cmap: str = "hot",
    show: bool = False,
) -> Figure:
    """Visualise pointwise |pred - ref| (or relative error) on the domain."""
    p_ = _to_np(pred).ravel()
    r_ = _to_np(ref).ravel()
    err = np.abs(p_ - r_)
    if relative:
        scale = np.abs(r_).max()
        err = err / (scale + 1e-12)
        label = "Relative error"
    else:
        label = "Absolute error"

    fig = plot_scalar(x, y, err, title=title, label=label, cmap=cmap, show=show)
    return fig


# ---------------------------------------------------------------------------
# Reference x surrogate x error, the standard comparison figure of a benchmark (#63)
# ---------------------------------------------------------------------------

def field_error_metrics(reference, prediction) -> dict:
    """The aggregate error of one field against its reference: ``l2`` (absolute), ``l2_relative`` (the L2 norm over
    the reference's RMS -- the number to quote), ``linf``, ``r2`` and ``n`` (the finite points compared).

    One definition for the figure and for every benchmark that quotes an error, so two tables cannot disagree.
    Non-finite values are left out: a masked wall or an empty patch is not an error of zero.
    """
    r = _to_np(reference).ravel().astype(float)
    p = _to_np(prediction).ravel().astype(float)
    if r.shape != p.shape:
        raise ValueError(f"prediction {p.shape} and reference {r.shape} differ: compare one value per point")
    ok = np.isfinite(r) & np.isfinite(p)
    if ok.sum() < 2:
        raise ValueError("fewer than two finite points: there is nothing to compare")
    r, p = r[ok], p[ok]
    diff = p - r
    l2 = float(np.sqrt(np.mean(diff ** 2)))
    rms = float(np.sqrt(np.mean(r ** 2)))
    denom = float(np.sum((r - r.mean()) ** 2))
    return {"n": int(ok.sum()), "l2": l2, "l2_relative": float(l2 / rms) if rms > 0 else float("nan"),
            "linf": float(np.abs(diff).max()), "r2": float(1.0 - np.sum(diff ** 2) / denom) if denom > 0
            else float("nan")}


@dataclass
class SolutionComparison:
    """The comparison figure and the numbers behind it: ``l2`` (absolute), ``l2_relative`` (of the reference's RMS),
    ``linf``, ``r2``, the number of points compared, and whether the error panel's scale was clipped."""

    figure: Figure
    l2: float
    l2_relative: float
    linf: float
    r2: float
    n: int
    clipped: bool
    percentile: float
    error_max: float

    @property
    def metrics(self) -> dict:
        """The numbers as a record a benchmark can store (JSON-ready, no arrays)."""
        return {"n": self.n, "l2": self.l2, "l2_relative": self.l2_relative, "linf": self.linf,
                "r2": self.r2, "error_max": self.error_max, "error_clipped": self.clipped,
                "error_percentile": self.percentile}

    def __float__(self) -> float:
        return float(self.l2_relative)


def _contour_panel(ax, x, y, f, *, levels, cmap, vmin, vmax, n_lines: int = 0):
    """Filled contours of ``f`` on ``(x, y)``: a structured grid when the points form one, else triangulated."""
    n = len(f)
    xs, ys = np.unique(np.round(x, 10)), np.unique(np.round(y, 10))
    if n and len(xs) * len(ys) == n:
        X, Y = x.reshape(len(xs), len(ys)), y.reshape(len(xs), len(ys))
        if np.allclose(X, xs[:, None]) and np.allclose(Y, ys[None, :]):     # x fastest, then y: a product grid
            F = f.reshape(len(xs), len(ys))
            cf = ax.contourf(X, Y, F, levels=levels, cmap=cmap, vmin=vmin, vmax=vmax)
            if n_lines:
                ax.contour(X, Y, F, levels=n_lines, colors="white", linewidths=0.4, alpha=0.5)
            return cf
    tri = mtri.Triangulation(x, y)
    cf = ax.tricontourf(tri, f, levels=levels, cmap=cmap, vmin=vmin, vmax=vmax)
    if n_lines:
        ax.tricontour(tri, f, levels=n_lines, colors="white", linewidths=0.4, alpha=0.5)
    return cf


def compare_solutions(
    x: ArrayLike,
    y: ArrayLike,
    reference: ArrayLike,
    prediction: ArrayLike,
    *,
    quantity: str = "field",
    unit: str = "",
    labels: tuple[str, str] = ("Reference", "Surrogate"),
    cmap: str | None = None,
    error_cmap: str = "magma",
    percentile: float = 99.0,
    coord_unit: str = "m",
    vmin: float | None = None,
    vmax: float | None = None,
    source: str = "",
    suptitle: str = "",
    figsize: tuple[float, float] | None = None,
    show: bool = False,
) -> SolutionComparison:
    """Reference, surrogate and |surrogate - reference| side by side, with the L2 error as a number (#63).

    x, y            : coordinates of the values, cell centres or nodes (1-D, or 2-D as a product grid)
    reference       : the trusted solution
    prediction      : the surrogate's answer on the same points
    quantity, unit  : what the colour bars say (``unit=""`` for a dimensionless field); the colour map is the
                      one the house theme registers for that quantity (``cmap=None``), or the one given
    percentile      : the error panel runs from 0 to this percentile of the error, and says when it clipped

    The two solution panels share one colour scale, computed over both, so the same colour means the same number in
    either: comparing them with two scales is what makes a wrong figure look right. The error panel has a scale of its
    own from zero (no zero-point is good news: the panel is a magnitude, not a difference in sign), clipped at
    ``percentile`` and labelled with the true maximum when it is clipped. The aggregate error is in the title and in
    the returned :class:`SolutionComparison` -- ``l2`` (absolute, in ``unit``), ``l2_relative`` (the L2 norm over the
    reference's RMS, which is the number to quote), ``linf``, ``r2`` and ``metrics`` for a benchmark record.

    Non-finite values (a masked wall, an empty patch) are left out of the numbers and out of the scale.
    """
    x_ = _to_np(x).ravel().astype(float)
    y_ = _to_np(y).ravel().astype(float)
    ref = _to_np(reference).ravel().astype(float)
    pred = _to_np(prediction).ravel().astype(float)
    if not (len(x_) == len(y_) == len(ref) == len(pred)):
        raise ValueError(f"x, y, reference and prediction must have one value per point: "
                         f"{len(x_)}, {len(y_)}, {len(ref)}, {len(pred)}")
    ok = np.isfinite(ref) & np.isfinite(pred)
    if ok.sum() < 2:
        raise ValueError("fewer than two finite points: there is nothing to compare")
    m = field_error_metrics(ref, pred)
    l2, linf, r2, rel = m["l2"], m["linf"], m["r2"], m["l2_relative"]
    err = np.abs(pred - ref)
    max_err = float(err[ok].max())
    hi_err = float(np.percentile(err[ok], percentile))
    if hi_err <= 0:                                  # every point right but one: the scale cannot be zero-wide
        hi_err, clipped = max_err if max_err > 0 else 1.0, max_err > 0
    else:
        clipped = max_err > hi_err * (1 + 1e-9)

    if cmap is None:                                       # the house map for the quantity, else the default
        try:
            cmap = field_cmap(quantity)
        except KeyError:
            cmap = get_cmap(DEFAULT_CMAP)
    else:
        cmap = get_cmap(cmap)
    error_cmap = get_cmap(error_cmap)

    lo = float(min(ref[ok].min(), pred[ok].min())) if vmin is None else float(vmin)
    hi = float(max(ref[ok].max(), pred[ok].max())) if vmax is None else float(vmax)
    if hi <= lo:
        hi = lo + (abs(lo) * 0.01 or 1.0)

    fig, axes = make_panel_figure(ncols=3, **({"figsize": figsize} if figsize else {}))
    axes = list(np.ravel(axes))
    levels = np.linspace(lo, hi, 65)
    err_levels = np.linspace(0.0, hi_err if hi_err > 0 else 1.0, 65)
    cf = None
    for ax, values, name in ((axes[0], ref, labels[0]), (axes[1], pred, labels[1])):
        cf = _contour_panel(ax, x_, y_, values, levels=levels, cmap=cmap, vmin=lo, vmax=hi)
        ax.set_title(name)
        ax.set_aspect("equal", adjustable="box")
        label(ax, ("x", coord_unit), ("y", coord_unit))
    ce = _contour_panel(axes[2], x_, y_, err, levels=err_levels, cmap=error_cmap, vmin=0.0, vmax=err_levels[-1])
    axes[2].set_title(f"|{labels[1]} - {labels[0]}|")
    axes[2].set_aspect("equal", adjustable="box")
    label(axes[2], ("x", coord_unit), ("y", coord_unit))

    colorbar(axes[1], cf, quantity, unit)                    # one colour bar for the two panels that share a scale
    colorbar(axes[2], ce, f"|{labels[1]} - {labels[0]}|", unit)
    panel_letters(fig, axes, xy=(0.03, 0.97), va="top", ha="left")
    fig.suptitle(suptitle or f"{quantity}: {labels[0]} and {labels[1]}, L2 = {l2:.4g} "
                             f"({100.0 * rel:.2f} % of the reference's RMS)", fontsize=11)
    note = (f"L2 = {l2:.4g}" + (f" {unit}" if unit else "") + f"   L2/RMS(ref) = {rel:.3f}"
            f"   max = {linf:.4g}" + (f" {unit}" if unit else "") + f"   R2 = {r2:.4f}   n = {m['n']}")
    if clipped:                                  # an honest scale says where it stopped and what was cut
        note += f"   error scale clipped at the {percentile:g}th percentile (max {err[ok].max():.3g})"
    fig.text(0.5, -0.02, note, ha="center", va="top", fontsize=8)
    if source:
        source_note(fig, source, y=-0.06)
    fig.tight_layout()
    if show:
        plt.show()
    return SolutionComparison(figure=fig, l2=l2, l2_relative=rel,
                              linf=linf, r2=r2, n=m["n"], clipped=clipped, percentile=percentile,
                              error_max=float(err.max()))



# ---------------------------------------------------------------------------
# A field on an arbitrary domain, as a picture and as a file a solver reads (#61)
# ---------------------------------------------------------------------------

_VTK_CELL_VERTEX = 1
#: what a VTK cell type is, for the two shapes this exporter writes
_VTK_CELL_TRIANGLE = 5


def write_vtu(path, points, fields, *, cells=None, title: str = "") -> str:
    """Write an unstructured grid in VTK XML format: ``points`` plus one data array per field.

    ``cells`` is omitted for a point cloud (one vertex cell per point, which is what a model evaluated on an arbitrary
    domain produces)
    a mesh passes its connectivity instead, as a sequence of index sequences or as the three arrays
    VTK wants (``offsets``, ``connectivity``, ``types``). The file is ASCII so that it diffs and so that no optional
    dependency is needed to write it
    ParaView, VTK and meshio all read it.
    """
    import os
    from xml.sax.saxutils import escape

    X = np.asarray(points, dtype=float)
    if X.ndim != 2 or X.shape[1] not in (2, 3):
        raise ValueError(f"points must be (n, 2) or (n, 3), got {X.shape}")
    if X.shape[1] == 2:                                   # VTK is three-dimensional: pad z with zeros
        X = np.column_stack([X, np.zeros(len(X))])
    n = len(X)
    data = {str(name): np.asarray(values, dtype=float) for name, values in fields.items()}
    for name, values in data.items():
        if values.shape[:1] != (n,):
            raise ValueError(f"field {name!r} has {values.shape[0] if values.ndim else 0} values for {n} points")

    if cells is None:
        offsets = np.arange(1, n + 1)
        connectivity = np.arange(n)
        types = np.full(n, _VTK_CELL_VERTEX)
    elif isinstance(cells, tuple) and len(cells) == 3:
        offsets, connectivity, types = (np.asarray(c, dtype=int) for c in cells)
    else:
        flat, offsets, types = [], [], []
        total = 0
        for cell in cells:
            indices = list(cell)
            flat.extend(indices)
            total += len(indices)
            offsets.append(total)
            types.append(_VTK_CELL_TRIANGLE if len(indices) == 3 else _VTK_CELL_VERTEX if len(indices) == 1 else 7)
        connectivity = np.asarray(flat, dtype=int)
        offsets, types = np.asarray(offsets, dtype=int), np.asarray(types, dtype=int)

    def flat(values: np.ndarray) -> str:
        return " ".join(repr(float(v)) if values.dtype.kind == "f" else str(int(v)) for v in values.ravel())

    lines = ['<?xml version="1.0"?>', '<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">',
             "  <UnstructuredGrid>", f'    <Piece NumberOfPoints="{n}" NumberOfCells="{len(offsets)}">']
    if title:
        lines.insert(4, f"  <FieldData><DataArray type=\"String\" Name=\"title\">{escape(title)}"
                        "</DataArray></FieldData>")
    lines += ["      <Points>", '        <DataArray type="Float64" NumberOfComponents="3" format="ascii">',
              "          " + " ".join(" ".join(repr(float(v)) for v in row) for row in X), "        </DataArray>",
              "      </Points>", "      <Cells>", '        <DataArray type="Int64" Name="connectivity" format="ascii">',
              "          " + flat(connectivity), "        </DataArray>",
              '        <DataArray type="Int64" Name="offsets" format="ascii">',
              "          " + flat(offsets), "        </DataArray>",
              '        <DataArray type="UInt8" Name="types" format="ascii">',
              "          " + flat(types), "        </DataArray>", "      </Cells>", "      <PointData>"]
    for name, values in data.items():
        components = 1 if values.ndim == 1 else values.shape[1]
        lines += [f'        <DataArray type="Float64" Name="{escape(name)}" NumberOfComponents="{components}" '
                  'format="ascii">', "          " + flat(values), "        </DataArray>"]
    lines += ["      </PointData>", "    </Piece>", "  </UnstructuredGrid>", "</VTKFile>"]
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def _domain_points(domain, n: int = 4096) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Sample a domain: a problem's bounds, ``{name: (lo, hi)}``, ``(lo, hi)`` or an explicit array of points."""
    if hasattr(domain, "domain_bounds"):
        bounds = dict(domain.domain_bounds)
        names = list(getattr(domain, "coords", None) or bounds)
    elif isinstance(domain, dict):
        bounds, names = dict(domain), list(domain)
    elif isinstance(domain, (tuple, list)) and len(domain) == 2:
        lo, hi = (np.atleast_1d(np.asarray(v, dtype=float)) for v in domain)
        names = [chr(ord("x") + i) for i in range(len(lo))]
        return _grid({n_: (lo[i], hi[i]) for i, n_ in enumerate(names)}, max(4, int(round(n ** (1 / len(lo))))))
    else:
        return np.asarray(domain, dtype=float), {}
    per_axis = max(4, int(round(n ** (1 / len(names)))))
    return _grid({name: tuple(bounds[name]) for name in names if name in bounds}, per_axis)


def _grid(bounds: dict[str, tuple[float, float]], per_axis: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """A regular grid over ``bounds``, with every axis it used returned so the picture knows its coordinates."""
    if not bounds:
        raise ValueError("the domain has no bounds: pass {name: (low, high)}, (lo, hi) or an array of points")
    axes = [np.linspace(lo, hi, per_axis) for lo, hi in bounds.values()]
    mesh = np.meshgrid(*axes, indexing="ij")
    points = np.column_stack([m.ravel() for m in mesh])
    return points, {name: axis for name, axis in zip(bounds, axes, strict=True)}


_FIELD_KINDS = ("auto", "scalar", "vector", "tensor")


def _field_kind(values: np.ndarray, kind: str) -> str:
    """What the columns of ``values`` are: one scalar, a vector, or a tensor.

    ``auto`` reads the width: 1 column is a scalar, 2 or 3 a vector, 6 or 9 a tensor (the components
    of a 3-D symmetric and a full tensor). Any other width, or 4 columns (which is as likely to be two
    vectors as a 2-D tensor), stays a scalar picture -- the VTU carries every column either way, and
    guessing a shape would put a label on the colour bar that the data does not support.
    """
    if kind not in _FIELD_KINDS:
        raise ValueError(f"kind must be one of {_FIELD_KINDS}, got {kind!r}")
    if kind != "auto":
        return kind
    cols = int(values.shape[1])
    if cols == 1:
        return "scalar"
    if cols in (2, 3):
        return "vector"
    if cols in (6, 9):
        return "tensor"
    return "scalar"


def _magnitude(values: np.ndarray, kind: str) -> tuple[np.ndarray, str]:
    """The single column a 2-D picture can draw, and the label that says what it is."""
    if kind == "vector":
        return np.linalg.norm(values, axis=1), "|u|"
    if kind == "tensor":
        return np.linalg.norm(values, axis=1), "||T||_F"
    return values[:, 0], ""


def _picture(kind: str, axes: dict[str, np.ndarray], X: np.ndarray, values: np.ndarray, names: list[str],
             title: str, cmap: str | None):
    """The figure for a 1-D profile, a 2-D map or a 3-D mid-plane. ``None`` when there is nothing to draw."""
    drawn, label = _magnitude(values, kind)
    caption = title or (f"{label} of {names[0]}" if label else names[0])
    if not axes:
        # an explicit point cloud brings no axes of its own. Drawing it against the point index is a real
        # plot of the values in mesh order -- and the axis says so, so nobody reads it as a spatial profile.
        if len(drawn) < 2:
            return None
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        ax.plot(np.arange(len(drawn)), drawn, color="#0081be", lw=1.4)
        ax.set_xlabel("point index")
        ax.set_ylabel(f"{caption}{' [' + label + ']' if label else ''}")
        ax.set_title(caption)
        ax.grid(alpha=0.25)
        return fig
    if len(axes) == 1:
        (x_name, x), = axes.items()
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        ax.plot(x, drawn[: len(x)], color="#0081be", lw=1.8)
        ax.set_xlabel(x_name)
        ax.set_ylabel(f"{caption}{' [' + label + ']' if label else ''}")
        ax.set_title(caption)
        ax.grid(alpha=0.25)
        return fig
    if len(axes) == 2:
        (nx_name, x), (ny_name, y) = list(axes.items())
        XX, YY = np.meshgrid(x, y, indexing="ij")
        fig = plot_scalar(XX, YY, drawn.reshape(len(x), len(y)), title=caption,
                          label=label or names[0], cmap=cmap or DEFAULT_CMAP)
        fig.axes[0].set_xlabel(nx_name)
        fig.axes[0].set_ylabel(ny_name)
        if kind == "vector" and values.shape[1] >= 2:
            ax = fig.axes[0]
            sx, sy = max(1, len(x) // 18), max(1, len(y) // 18)
            u = values[:, 0].reshape(len(x), len(y))
            v = values[:, 1].reshape(len(x), len(y))
            ax.quiver(XX[::sx, ::sy], YY[::sx, ::sy], u[::sx, ::sy], v[::sx, ::sy], color="white",
                      alpha=0.75, angles="xy", scale_units="xy", scale=None)
        return fig
    if len(axes) >= 3:
        from .style import use_theme

        use_theme("report")
        last = list(axes.values())[-1]
        mid = np.argmin(np.abs(last - last[len(last) // 2]))
        mask = np.isclose(X[:, -1], last[mid])
        fig, ax = plt.subplots(figsize=(7.2, 5.4))
        sc = ax.scatter(X[mask, 0], X[mask, 1], c=drawn[mask], cmap=cmap or DEFAULT_CMAP, s=6)
        fig.colorbar(sc, ax=ax, label=label or names[0])
        ax.set_xlabel(list(axes)[0])
        ax.set_ylabel(list(axes)[1])
        ax.set_title(f"{caption} on the mid-plane {list(axes)[-1]} = {last[mid]:g}")
        ax.set_aspect("equal")
        return fig
    return None


def render_field(model, domain=None, *, out: str = "field", field_names: Sequence[str] | None = None,
                 points=None, title: str = "", cmap: str | None = None,
                 n: int = 4096, dpi: int = 200, image: bool = True, kind: str = "auto",
                 trajectory: Sequence = None, times: Sequence[float] | None = None,
                 fps: float = 12.0) -> dict[str, Any]:
    """Evaluate ``model`` on ``domain`` and write the picture and the VTU of the same numbers.

    This is the one entry point for a field: scalar, vector or tensor, on a 1-D, 2-D or 3-D domain,
    as one instant or as a trajectory.

    ``model`` is anything with ``predict`` (a ``Solution``, a trained network wrapper) or a callable taking the
    points. ``domain`` is a ``PhysicalProblem`` (its bounds are used), ``{name: (low, high)}``, ``(lo, hi)`` or an
    explicit array of points through ``points=``. ``n`` is the point budget of the grid it builds, shared between
    the axes. The VTU always carries every field on every point
    the picture is drawn for a 1-D grid as a profile,
    for a 2-D one as a map, and for a 3-D one as the mid-plane slice in the last coordinate, which is the one a
    reader can look at without a 3-D viewer.

    ``kind`` says what the columns are: ``"scalar"`` (the first column is drawn), ``"vector"`` (2 or 3 columns;
    the magnitude is drawn and, on a 2-D grid, the arrows over it) or ``"tensor"`` (6 or 9 columns
    the Frobenius
    norm is drawn). ``"auto"`` reads it from the width, and a width it cannot interpret stays a scalar picture
    rather than being given a label the data does not support.

    ``trajectory`` makes it a time series: a sequence of models (or of arrays, one per instant) evaluated on the
    same domain, each written as ``<out>-<i>.png`` and ``<out>-<i>.vtu``, then joined into ``<out>.gif`` and, when
    ``ffmpeg`` is on ``PATH``, ``<out>.mp4``. ``times`` labels the frames
    ``fps`` is the playback rate.

    Returns ``{"vtu": ..., "image": ...}`` -- the same numbers in the two forms the issue asks for -- and, for a
    trajectory, also ``{"frames": [...], "gif": ..., "mp4": ...}``.
    """
    if trajectory is not None:
        return _render_trajectory(trajectory, domain, out=out, field_names=field_names, points=points, title=title,
                                  cmap=cmap, n=n, dpi=dpi, kind=kind, times=times, fps=fps)
    if points is not None:
        X, axes = np.asarray(points, dtype=float), {}
    else:
        X, axes = _domain_points(domain, n=n)
    try:
        raw = model.predict(X)
    except AttributeError:
        raw = model(X)
    values = _to_np(raw)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or values.shape[0] != len(X):
        raise ValueError(f"the model returned {values.shape} for {len(X)} points: expected (n,) or (n, n_fields)")
    names = list(field_names or getattr(model, "fields", None) or
                 [f"field_{i}" for i in range(values.shape[1])])
    if len(names) != values.shape[1]:
        raise ValueError(f"{len(names)} field names for {values.shape[1]} columns")
    what = _field_kind(values, kind)
    stem = str(out)
    # a 1-D domain is written as a mesh on the plane y = 0: a VTU has no 1-D points, and dropping the
    # column instead would move the profile into a different file from the picture it belongs to
    Xv = X if X.shape[1] >= 2 else np.column_stack([X, np.zeros(len(X))])
    vtu = write_vtu(f"{stem}.vtu", Xv, {name: values[:, i] for i, name in enumerate(names)}, title=title)
    written: dict[str, Any] = {"vtu": vtu, "kind": what, "n_points": int(len(X)),
                               "range": {name: [float(np.nanmin(values[:, i])), float(np.nanmax(values[:, i]))]
                                         for i, name in enumerate(names)}}
    if not image:
        return written
    fig = _picture(what, axes, X, values, names, title, cmap)
    if fig is not None:
        from .style import save_figure

        written["image"] = save_figure(fig, stem, formats=("png",))[0]
        plt.close(fig)
    return written


def _render_trajectory(trajectory, domain, *, out: str, field_names, points, title, cmap, n, dpi, kind, times,
                       fps) -> dict[str, Any]:
    """Every instant through :func:`render_field`, then the frames joined into a GIF and, if possible, an MP4."""
    from pathlib import Path as _Path

    frames_any = list(trajectory)
    if not frames_any:
        raise ValueError("a trajectory needs at least one instant")
    times = list(times) if times is not None else list(range(len(frames_any)))
    if len(times) != len(frames_any):
        raise ValueError(f"{len(times)} times for {len(frames_any)} instants")
    stem = _Path(str(out))
    per_frame, written = [], {"frames": [], "vtu": [], "kind": None}
    for i, (t, model) in enumerate(zip(times, frames_any, strict=True)):
        one = render_field(model, domain, out=str(stem.with_name(f"{stem.name}-{i:03d}")),
                           field_names=field_names, points=points,
                           title=(title + " " if title else "") + f"t = {t:g}", cmap=cmap, n=n, dpi=dpi,
                           image=True, kind=kind)
        written["kind"] = one["kind"]
        written["vtu"].append(one["vtu"])
        if "image" in one:
            per_frame.append(one["image"])
            written["frames"].append(one["image"])
    if len(per_frame) < 2:
        raise ValueError("a trajectory needs at least two pictures to animate")
    try:
        from PIL import Image

        frames = [Image.open(fp).convert("RGB") for fp in per_frame]
        gif = stem.with_suffix(".gif")
        frames[0].save(gif, save_all=True, append_images=frames[1:], duration=int(1000 / max(fps, 1e-6)), loop=0)
        written["gif"] = str(gif)
    except ImportError:  # pragma: no cover - Pillow ships with matplotlib
        written["gif"] = None
    from .orbit import _write_mp4

    mp4 = stem.with_suffix(".mp4")
    try:
        _write_mp4(mp4, [np.asarray(Image.open(fp).convert("RGB")) for fp in per_frame], float(fps))
        written["mp4"] = str(mp4)
    except RuntimeError as exc:                      # no ffmpeg: the GIF is the record, and the reason is kept
        written["mp4"] = None
        written["mp4_note"] = str(exc)[:200]
    return written


__all__ = ["plot_scalar", "plot_scalar_3d", "plot_vectors", "plot_streamlines", "compare_fields", "plot_error",
           "write_vtu", "render_field"]
