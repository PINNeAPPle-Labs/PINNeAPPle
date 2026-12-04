"""The figures of ``docs/MODELS_AND_DATASETS.md``: what a model answers and what a dataset holds, drawn from the
artifacts themselves.

    python scripts/zoo/figures.py                  # every figure into docs/figures/zoo/
    python scripts/zoo/figures.py --only lpm_car sim_openfoam_ahmed_body

Nothing here is a mock-up. A model figure predicts the held-out design the release ships and draws it beside the
reference it is scored against; a dataset figure draws the arrays ``pp.datasets.load`` returns, in the plane they live
in -- a 3-D body is drawn in 3-D, because a projection of it into two axes is what hides the geometry a reader is
trying to judge.

Palette: ChordIQ's (``chordiq.net``), on the dark ground the site uses -- ``#0d0d0d`` paper, ``#e07291`` accent.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIGDIR = ROOT / "docs" / "figures" / "zoo"

#: ChordIQ's palette (--brand-pink #e07291 on --brand-black), in the greys the site's dark theme uses.
PAPER = "#0d0d0d"
PANEL = "#141414"
GRID = "#2b2b2b"
INK = "#f2f2f2"
MUTED = "#9a9a9a"
PINK = "#e07291"
PASTEL = "#ffc2d1"
FIELD = "magma"
VELOCITY = "inferno"

plt.rcParams.update({
    "figure.facecolor": PAPER, "savefig.facecolor": PAPER, "axes.facecolor": PANEL,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GRID, "axes.titlecolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID, "grid.linewidth": .6,
    "axes.grid": True, "axes.linewidth": .8, "font.size": 9, "axes.titlesize": 10,
    "axes.titleweight": "bold", "legend.facecolor": PANEL, "legend.edgecolor": GRID,
    "legend.fontsize": 8, "figure.dpi": 130, "savefig.bbox": "tight", "savefig.pad_inches": .12,
})


def _save(fig, name: str, **savefig_kwargs) -> Path:
    FIGDIR.mkdir(parents=True, exist_ok=True)
    path = FIGDIR / f"{name}.png"
    fig.savefig(path, pil_kwargs={"optimize": True}, **savefig_kwargs)
    plt.close(fig)
    return path


def _panel3d(fig, index: int, title: str):
    ax = fig.add_subplot(index, projection="3d")
    ax.set_facecolor(PANEL)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0.08, 0.08, 0.08, 1.0))
        axis.line.set_color(GRID)
        axis.label.set_color(INK)
    ax.tick_params(colors=MUTED, labelsize=7)
    ax.grid(True)
    ax.set_title(title)
    ax.view_init(elev=20, azim=-62)
    return ax


# ----------------------------------------------------------------------------------------- photoreal (pp.viz)
def _photoreal(mesh, field: str, values, out: Path, *, cmap: str = FIELD, size=(1400, 800),
               title: str | None = None, source_points: np.ndarray | None = None) -> bool:
    """Render a real surface with the library's photoreal path (``pp.viz`` -> Blender Cycles).

    The figure is the field on the body, shaded, lit and colour-barred by
    :func:`pinneapple_tools.visualization.studio.blender.render` -- the same renderer the Studio uses for its 3-D
    views. It returns False when Blender is not available, and the caller falls back to the matplotlib drawing: a
    machine without Blender still gets the figure, just a plainer one."""
    try:
        from pinneapple_tools.visualization.studio import blender, to_scene
    except Exception:                                                              # noqa: BLE001
        return False
    try:
        mesh = mesh.copy()
        values = np.asarray(values, float).ravel()
        if mesh.n_cells == values.size and mesh.n_points != values.size:
            mesh.cell_data[field] = values              # a per-face field (a boundary patch) becomes per-vertex
            mesh = mesh.cell_data_to_point_data()
            values = np.asarray(mesh.point_data[field], float).ravel()
        if mesh.n_points != values.size:
            # the reconstructed skin has its own vertices: each takes the value of the nearest body point, which is
            # what the field is defined on -- interpolating mantains the field on the surface the model was given
            from scipy.spatial import cKDTree
            if source_points is None:
                raise ValueError(f"{values.size} values for {mesh.n_points} surface points and no source points")
            _, idx = cKDTree(np.asarray(source_points, float)).query(mesh.points)
            values = values[idx]
        mesh[field] = values
        scene = to_scene(mesh, fields={field: np.asarray(values, float)}, name="body")
        kwargs = dict(field=field, background="dark", size=size, cmap=cmap, title=title or field, colorbar_on=True,
                      samples=48)
        if blender.blender_executable() is None:        # bpy in-process, or nothing
            blender.render(scene, str(out), **kwargs)
        else:                                           # the Blender binary, headless -- what this machine has
            blender.render_headless(scene, str(out), **kwargs)
        return out.exists()
    except Exception as exc:                                                       # noqa: BLE001
        print(f"    photoreal render unavailable ({type(exc).__name__}: {exc}); drawing with matplotlib")
        return False


def _side_by_side(images: list[Path], out: Path) -> Path:
    """Two renders into one figure, left and right, at the same height (the reference beside the model)."""
    from PIL import Image

    shots = [Image.open(p).convert("RGB") for p in images]
    height = min(im.height for im in shots)
    shots = [im.resize((int(im.width * height / im.height), height)) for im in shots]
    gap = 8
    canvas = Image.new("RGB", (sum(im.width for im in shots) + gap * (len(shots) - 1), height), (13, 13, 13))
    x = 0
    for im in shots:
        canvas.paste(im, (x, 0))
        x += im.width + gap
    canvas.save(out, optimize=True)
    return out


def _reconstructed(points: np.ndarray, decimate: float = .35):
    """A surface through a cloud of body points (the design spaces ship the skin, not an interior)."""
    import pyvista as pv

    cloud = pv.PolyData(np.asarray(points, float))
    cloud = cloud.clean()
    surf = cloud.reconstruct_surface(nbr_sz=12, sample_spacing=float(np.ptp(points, axis=0).max()) / 120)
    if decimate and surf.n_cells > 400_000:
        surf = surf.decimate(1 - min(.9, 400_000 / surf.n_cells))
    return surf.compute_normals(cell_normals=False, point_normals=True, auto_orient_normals=True)


def _openfoam_patch(case: Path, patch_name: str, field: str, time_name: str):
    """One boundary patch of one OpenFOAM case as a shaded surface, with the field of the cells that own its faces.

    The case's ``polyMesh`` already holds what is needed: the boundary list says which slice of the face list belongs
    to which patch, and every face carries its owner cell -- so the body surface and the field on it come out of the
    solver's own files, with no reconstruction guessed from a point cloud."""
    import pyvista as pv

    from pinneapple_simulation.external_solvers.openfoam import binary_reader as _bin

    meshdir = case / "constant" / "polyMesh"
    points = _bin.read_vector_field_points((meshdir / "points").read_bytes())
    offsets, indices = _bin.read_face_compact_list((meshdir / "faces").read_bytes())
    owner = _bin.read_label_list((meshdir / "owner").read_bytes())
    text = (meshdir / "boundary").read_text(errors="replace")
    start = int(re.search(patch_name + r"\s*\{[^}]*?startFace\s+(\d+)", text).group(1))
    count = int(re.search(patch_name + r"\s*\{[^}]*?nFaces\s+(\d+)", text).group(1))
    values, _uniform, _n = _bin.read_internal_field((case / time_name / field).read_bytes())
    values = np.asarray(values, float)
    if values.ndim == 2:
        values = np.linalg.norm(values, axis=1)
    cells, cells_field = [], []
    for f in range(start, start + count):
        lo, hi = int(offsets[f]), int(offsets[f + 1])
        verts = indices[lo:hi]
        cells.append(len(verts))                       # the flat cell array pyvista wants: [n, i0, .., n, j0, ..]
        cells.extend(int(v) for v in verts)
        cells_field.append(float(values[int(owner[f])]))
    poly = pv.PolyData(points, np.asarray(cells, dtype=np.int64))
    return poly, np.asarray(cells_field, float)


# --------------------------------------------------------------------------------------------- the design spaces
class _nothing:
    """A context manager that yields no directory, so the photoreal branch is skipped without a second code path."""

    def __enter__(self):
        return ""

    def __exit__(self, *exc):
        return False


def _lpm_frame(name: str):
    """The stored held-out sample of one design space and the model's answer on every design in it."""
    import torch

    import pinneapple as pp

    model = pp.zoo.load(name)
    cases = model.reference_cases("heldout")
    scales = np.asarray(model.family.scales, dtype=float)
    designs = []
    for params, design, target in model._designs_from_cases(cases):
        with torch.no_grad():
            pred = model.module.predict(design)["mean"].detach().cpu().numpy()
        designs.append({"params": params, "points": np.asarray(design.points),
                        "pred": pred if pred.ndim == 2 else pred[:, None],
                        "target": np.asarray(target) * scales,      # the stored target is divided by the scales
                        "pred_phys": (pred if pred.ndim == 2 else pred[:, None]) * scales})
    names = [o["name"] for o in model.card.outputs][: len(designs[0]["target"][0])]
    return model, designs, names


def _rel_l2(design) -> float:
    num = float(np.linalg.norm(design["pred_phys"] - design["target"]))
    den = float(np.linalg.norm(design["target"])) or 1.0
    return num / den


def _lpm_surface(name: str) -> str:
    """A design-space model on its first held-out design: reference above, prediction below, one column per field."""
    model, designs, fields = _lpm_frame(name)
    design = designs[0]
    pts, ref, pred = design["points"], design["target"], design["pred_phys"]
    n = len(fields)
    span = np.ptp(pts, axis=0)
    data_ratio = float(span[1] / span[0]) if span[0] else 1.0
    # ``set_aspect(a)`` scales the *data* ratio, so a thin body (an airfoil is 4 long and 0.2 thick) drawn at a = 1
    # collapses into a sliver. The short axis is stretched until the box is about a third as tall as it is wide.
    aspect = 1.0 if data_ratio >= .3 else float(min(12.0, .32 / max(data_ratio, 1e-6)))
    fig, axes = plt.subplots(n, 2, figsize=(10, 2.1 * n + .8), squeeze=False)
    for j in range(n):
        lo = min(ref[:, j].min(), pred[:, j].min())
        hi = max(ref[:, j].max(), pred[:, j].max())
        sc = None
        for col, (values, label) in enumerate(((ref[:, j], "reference"), (pred[:, j], "model"))):
            ax = axes[j][col]
            sc = ax.scatter(pts[:, 0], pts[:, 1], c=values, s=2.4, cmap=FIELD, vmin=lo, vmax=hi, linewidths=0)
            ax.set_aspect(aspect)
            ax.set_title(f"{fields[j]} — {label}", fontsize=9)
            ax.tick_params(labelsize=7)
            ax.grid(False)
            if col == 0:
                ax.set_ylabel("y", fontsize=8)
            if j == n - 1:
                ax.set_xlabel("x", fontsize=8)
        cb = fig.colorbar(sc, ax=list(axes[j]), fraction=.03, pad=.015)
        cb.set_label(fields[j], fontsize=8)
        cb.ax.tick_params(colors=MUTED, labelsize=7)
        cb.outline.set_edgecolor(GRID)
    fig.suptitle(f"{name} · held-out design 0 · relative L2 {_rel_l2(design):.3f}", color=INK, fontsize=11,
                 fontweight="bold")
    fig.subplots_adjust(hspace=.45, wspace=.12, top=.86)
    _save(fig, name)
    grouped = model.evaluate_splits(("heldout",))["heldout/relative_l2"]
    note = "" if aspect == 1.0 else " Both axes are the family's length units; the short axis is stretched."
    return (f"Design 0 of the held-out sample the release ships: the family's reference field (left) and the model's "
            f"answer (right) on the same surface points, relative L2 {_rel_l2(design):.3f} on this design and "
            f"{grouped:.3f} grouped over all {len(designs)} designs.{note}")


def _lpm_surface_3d(name: str, label: str = "", photoreal: bool = True) -> str:
    """The 3-D design spaces, drawn in 3-D: the body coloured by the field, reference beside the model.

    ``photoreal`` puts the body through the library's renderer, which needs a surface the points actually describe --
    the Ahmed body's 17 510 points do; the CRM corpus' 2 048 do not, and a reconstructed skin there would be an
    invented shape, so that one is drawn as the point cloud it is."""
    model, designs, fields = _lpm_frame(name)
    label = label or name
    design = designs[0]
    pts, ref, pred = design["points"], design["target"][:, 0], design["pred_phys"][:, 0]
    if pts.shape[1] == 2:                                    # a body the family stores flat: give it a z of zeros
        pts = np.column_stack([pts, np.zeros(len(pts))])
    lo, hi = min(ref.min(), pred.min()), max(ref.max(), pred.max())
    import tempfile

    with (tempfile.TemporaryDirectory() if photoreal else _nothing()) as tmp:
        shots = []
        try:
            surf = _reconstructed(pts) if photoreal else None
        except Exception as exc:                                                   # noqa: BLE001
            print(f"    surface reconstruction failed ({type(exc).__name__}); drawing the cloud")
            surf = None
        if surf is not None:
            for values, part in ((ref, "reference"), (pred, "model")):
                shot = Path(tmp) / f"{part}.png"
                if _photoreal(surf, fields_name := fields[0], values, shot, title=f"{fields[0]} — {part}",
                              size=(900, 620), source_points=pts):
                    shots.append(shot)
            if len(shots) == 2:
                _side_by_side(shots, FIGDIR / f"{name}.png")
                grouped = model.evaluate_splits(("heldout",))["heldout/relative_l2"]
                return (f"The {label} of design 0 of the held-out sample, rendered with the library's photoreal path "
                        f"(`pp.viz` over Blender Cycles) and coloured by {fields_name}: the family's reference (left) "
                        f"and the model (right). Relative L2 {_rel_l2(design):.3f} on this design, {grouped:.3f} "
                        f"grouped over all {len(designs)}.")
    fig = plt.figure(figsize=(10, 4.3))
    for i, (values, part) in enumerate(((ref, "reference"), (pred, "model")), start=1):
        ax = _panel3d(fig, 120 + i, f"{fields[0]} — {part}")
        sc = ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=values, s=2.2, cmap=FIELD, vmin=lo, vmax=hi,
                        linewidths=0, depthshade=False)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
        ax.set_box_aspect((np.ptp(pts[:, 0]) + .2, np.ptp(pts[:, 1]) + .2, max(np.ptp(pts[:, 2]), .3)))
        for axis, values_ in ((ax.xaxis, pts[:, 0]), (ax.yaxis, pts[:, 1]), (ax.zaxis, pts[:, 2])):
            axis.set_ticks(np.round(np.linspace(values_.min(), values_.max(), 4), 2))
    fig.subplots_adjust(wspace=.02, right=.9)
    cb = fig.colorbar(sc, ax=fig.axes, fraction=.02, pad=.02)
    cb.set_label(fields[0], fontsize=8)
    cb.ax.tick_params(colors=MUTED, labelsize=7)
    cb.outline.set_edgecolor(GRID)
    fig.suptitle(f"{name} · {label} · held-out design 0 · relative L2 {_rel_l2(design):.3f}", color=INK, fontsize=11,
                 fontweight="bold")
    _save(fig, name)
    grouped = model.evaluate_splits(("heldout",))["heldout/relative_l2"]
    return (f"The {label} of design 0 of the held-out sample, drawn as the 2 048 surface points the corpus gives (a "
            f"reconstructed skin from that many points would be an invented shape), coloured by {fields[0]}: the "
            f"family's reference (left) and the model (right). Relative L2 {_rel_l2(design):.3f} on this design, "
            f"{grouped:.3f} grouped over all {len(designs)}.")


def _parity(name: str, split: str = "test", what: str = "") -> str:
    """Predicted against reference on a stored split: a parity plot per output, on the 45° line."""
    import pinneapple as pp

    model = pp.zoo.load(name)
    X, Y = model.reference(split)
    X = np.atleast_2d(np.asarray(X, float))
    Y = np.atleast_2d(np.asarray(Y, float))
    P = model.predict(X)
    pred = np.column_stack([np.asarray(P[k]).ravel() for k in model.reference_outputs])
    k = min(Y.shape[1], pred.shape[1], 3)
    fig, axes = plt.subplots(1, k, figsize=(3.2 * k, 3.3), squeeze=False)
    lines = []
    for j in range(k):
        ax = axes[0][j]
        good = np.isfinite(Y[:, j]) & np.isfinite(pred[:, j])
        y, p = Y[good, j], pred[good, j]
        ax.scatter(y, p, s=9, color=PINK, alpha=.85, linewidths=0)
        lo, hi = float(min(y.min(), p.min())), float(max(y.max(), p.max()))
        pad = .05 * (hi - lo or 1.0)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=MUTED, lw=1, ls="--")
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlabel("reference")
        ax.set_ylabel("model")
        ax.set_title(model.reference_outputs[j])
        mae = float(np.mean(np.abs(p - y)))
        lines.append(f"{model.reference_outputs[j]} MAE {mae:.4g}")
    fig.suptitle(f"{name} · {split} split · {len(Y)} cases", color=INK, fontsize=11, fontweight="bold")
    fig.tight_layout()
    _save(fig, name)
    return f"Model against reference on the {len(Y)} cases of the {split} split ({'; '.join(lines)}). {what}".strip()


def _zhu_curve() -> str:
    """The 1-D solidification model on the closed-form reference it is scored against."""
    import pinneapple as pp

    model = pp.zoo.load("zhu_solidification_1d")
    eta, exact = model.reference("heldout")
    eta = np.asarray(eta, float).ravel()
    exact = np.asarray(exact, float).ravel()
    pred = np.asarray(model.predict(eta[:, None])["temperature_k"]).ravel()
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.2))
    axes[0].plot(eta, exact, color=INK, lw=2, label="reference (root finding)")
    axes[0].plot(eta, pred, color=PINK, lw=1.6, ls="--", label="model")
    axes[0].set_xlabel(r"similarity coordinate $\eta$")
    axes[0].set_ylabel("temperature (K)")
    axes[0].legend()
    axes[0].set_title("the field")
    axes[1].plot(eta, pred - exact, color=PINK, lw=1.2)
    axes[1].set_xlabel(r"$\eta$")
    axes[1].set_ylabel("model − reference (K)")
    axes[1].set_title("residual")
    fig.suptitle("zhu_solidification_1d · held-out reference", color=INK, fontsize=11, fontweight="bold")
    fig.tight_layout()
    _save(fig, "zhu_solidification_1d")
    rmse = float(np.sqrt(np.mean((pred - exact) ** 2)))
    return (f"The modelled temperature against the study's own root-found similarity solution, and the residual "
            f"(RMSE {rmse:.4f} K).")


def _windfarm() -> str:
    """The wind-farm surrogate on the layout its own example uses: the 50 × 50 plane it predicts."""
    import pinneapple as pp

    model = pp.zoo.load("windfarm_fno")
    turbines = [[100.0, 200.0], [300.0, 200.0]]      # the layout of the model's own example
    out = model.predict_layout(turbines, 8.0)
    u = np.asarray(out["u_m_s"]).ravel()
    side = int(round(np.sqrt(u.size)))
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    mesh = ax.pcolormesh(u.reshape(side, side), cmap=VELOCITY, shading="auto")
    ax.plot(*zip(*turbines, strict=False), "o", color=PASTEL, ms=5, label="turbines")
    ax.set_aspect("equal")
    ax.set_xlabel("cell")
    ax.set_ylabel("cell")
    ax.legend(loc="upper right")
    ax.grid(False)
    cb = fig.colorbar(mesh, ax=ax, fraction=.046, pad=.03)
    cb.set_label("u (m/s)")
    cb.ax.tick_params(colors=MUTED, labelsize=7)
    cb.outline.set_edgecolor(GRID)
    ax.set_title("windfarm_fno · two turbines, inlet 8 m/s")
    _save(fig, "windfarm_fno")
    return (f"The model's own steady velocity plane ({side} × {side}) for two turbines in a row at an 8 m/s "
            f"inlet, with the turbine positions marked. It is the model's output, not a reference field: the archive "
            f"the study scored it against is external and is not shipped.")


# -------------------------------------------------------------------------------------------------- the datasets
def _su2() -> str:
    import pinneapple as pp

    d = pp.datasets.load("sim_su2_naca0012_euler", "surface")
    h = pp.datasets.load("sim_su2_naca0012_euler", "history")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.2))
    axes[0].scatter(d["x"], d["density"], s=10, color=PINK, linewidths=0)
    axes[0].plot(d["x"], d["density"], color=PINK, lw=.8, alpha=.6)
    axes[0].set_xlabel("x (m)")
    axes[0].set_ylabel("density at the surface (kg/m³)")
    axes[0].set_title("surface distribution")
    rms = np.asarray(h["rms_rho"], float)
    axes[1].semilogy(h["inner_iter"], np.maximum(rms, 1e-16), color=PASTEL, lw=1.2, label="RMS residual of ρ")
    twin = axes[1].twinx()
    twin.plot(h["inner_iter"], h["cl"], color=PINK, lw=1.4, label="CL")
    twin.set_ylabel("CL", color=PINK)
    twin.tick_params(colors=PINK)
    twin.grid(False)
    axes[1].set_xlabel("inner iteration")
    axes[1].set_ylabel("RMS residual", color=PASTEL)
    axes[1].set_title("convergence")
    fig.suptitle("sim_su2_naca0012_euler · 200 surface points, 3000 iterations", color=INK, fontsize=11,
                 fontweight="bold")
    fig.tight_layout()
    _save(fig, "sim_su2_naca0012_euler")
    return (f"Density along the airfoil surface and the solver's own convergence: RMS residual of ρ (falling over "
            f"{len(rms)} inner iterations) against CL, ending at CL = {float(h['cl'][-1]):.4f}, "
            f"CD = {float(h['cd'][-1]):.5f}.")


def _calculix() -> str:
    import pinneapple as pp

    nodes = pp.datasets.load("sim_calculix_pipe_param", "nodes")
    cases = pp.datasets.load("sim_calculix_pipe_param", "cases")
    off = nodes["offsets"]
    coords, vm = nodes["coords_m"], nodes["von_mises_pa"]
    k = len(cases["param"])
    fig = plt.figure(figsize=(10, 6.4))
    hi = float(np.percentile(vm, 99.5))
    for i in range(k):
        ax = _panel3d(fig, 230 + i + 1, f"{cases['label'][i].decode() if isinstance(cases['label'][i], bytes) else cases['label'][i]}")
        lo, up = int(off[i]), int(off[i + 1])
        # the solver writes in metres; the study varies millimetres, so the axes are millimetres here
        xyz = coords[lo:up] * 1000.0
        sc = ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], c=np.minimum(vm[lo:up], hi), s=2.2, cmap=FIELD,
                        linewidths=0, depthshade=False)
        ax.set_xlabel("x (mm)", fontsize=7)
        ax.set_ylabel("y (mm)", fontsize=7)
        ax.set_zlabel("z (mm)", fontsize=7)
        ax.tick_params(labelsize=6)
    cb = fig.colorbar(sc, ax=fig.axes, fraction=.018, pad=.02)
    cb.set_label("von Mises (Pa)")
    cb.ax.tick_params(colors=MUTED, labelsize=7)
    cb.outline.set_edgecolor(GRID)
    fig.suptitle("sim_calculix_pipe_param · six static cases, von Mises at the nodes", color=INK, fontsize=11,
                 fontweight="bold")
    _save(fig, "sim_calculix_pipe_param")
    return (f"The six cases at once: nodal von Mises stress on each case's own mesh (the cases do not share one — "
            f"changing the diameter or the wall thickness re-meshes the part), colour scale clipped at the 99.5th "
            f"percentile ({hi:.3g} Pa) so the body of the field is visible.")


def _ladder() -> str:
    import pinneapple as pp

    d = pp.datasets.load("sim_openfoam_naca0012_rans_ladder", "cases")
    off = d["offsets"]
    pts, p = d["cell_xyz_m"], d["p"]
    fig, axes = plt.subplots(1, len(off) - 1, figsize=(11, 3.0), squeeze=False)
    for i, ax in enumerate(axes[0]):
        lo, up = int(off[i]), int(off[i + 1])
        sc = ax.scatter(pts[lo:up, 0], pts[lo:up, 1], c=p[lo:up], s=1.4, cmap=FIELD, linewidths=0)
        ax.set_aspect("equal")
        ax.set_title(f"case {i}", fontsize=9)
        ax.tick_params(labelsize=6)
        ax.grid(False)
        ax.set_xlabel("x (m)", fontsize=7)
        if i == 0:
            ax.set_ylabel("y (m)", fontsize=7)
    cb = fig.colorbar(sc, ax=axes.ravel().tolist(), fraction=.016, pad=.015)
    cb.set_label("p/ρ (m²/s²)")
    cb.ax.tick_params(colors=MUTED, labelsize=7)
    cb.outline.set_edgecolor(GRID)
    desc = pp.datasets.info("sim_openfoam_naca0012_rans_ladder").splits["cases"]["description"]
    fig.suptitle("sim_openfoam_naca0012_rans_ladder · kinematic pressure on the four cases", color=INK, fontsize=11,
                 fontweight="bold")
    _save(fig, "sim_openfoam_naca0012_rans_ladder")
    return f"The four cases of the grid study side by side, coloured by kinematic pressure. {desc}."


def _foam_3d(name: str, field: str, label: str, cmap: str, extra: str = "") -> str:
    """One decomposed or multi-region OpenFOAM case drawn in 3-D, coloured by one field."""
    import pinneapple as pp

    info = pp.datasets.info(name)
    split = next(iter(info.splits))
    d = pp.datasets.load(name, split=split)
    pts, values = np.asarray(d["cell_xyz_m"], float), np.asarray(d[field], float)
    span = np.maximum(np.ptp(pts, axis=0), 1e-9)
    # The longest axis goes on screen-x. A duct, a heat-exchanger core or a pipe is far longer than it is wide, and
    # drawn upright it spends the width of the page on the two axes that carry a couple of centimetres -- while its
    # tick labels, four to an axis, print on top of one another.
    long_axis = int(np.argmax(span))
    order = [long_axis] + [i for i in range(3) if i != long_axis]
    axis_names = ("x", "y", "z")
    drawn, rank = pts[:, order], np.argsort(values)
    thin = span.min() / span.max() < .2
    fig = plt.figure(figsize=(7.4, 3.4) if thin else (7.4, 5.4))
    ax = _panel3d(fig, 111, f"{name} · {label}")
    sc = ax.scatter(drawn[rank, 0], drawn[rank, 1], drawn[rank, 2], c=values[rank], s=1.4, cmap=cmap, linewidths=0,
                    depthshade=False)
    ax.set_box_aspect(tuple(np.clip(span[order] / span.max(), .18, 1.0) * 3), zoom=1.12 if thin else 1.0)
    for axis, column in ((ax.xaxis, drawn[:, 0]), (ax.yaxis, drawn[:, 1]), (ax.zaxis, drawn[:, 2])):
        # four labels to an axis, except across a cross-section that spans centimetres: there three already touch
        axis.set_ticks(np.linspace(column.min(), column.max(), 4 if not thin or axis is ax.xaxis else 3))
        axis.label.set_fontsize(8)
    ax.set_xlabel(f"{axis_names[order[0]]} (m)", fontsize=8)
    if thin:                                    # the cross-section is a few centimetres: only the long axis is ticked
        ax.set_yticks([])
        ax.set_zticks([])
        ax.set_ylabel("")
        ax.set_zlabel("")
        ax.set_title(f"{name} · {label}\n{axis_names[order[1]]} and {axis_names[order[2]]} span "
                     f"{span.min() * 100:.1f} cm; their ranges are in the dataset card", fontsize=9)
    else:
        ax.set_ylabel(f"{axis_names[order[1]]} (m)", fontsize=8)
        ax.set_zlabel(f"{axis_names[order[2]]} (m)", fontsize=8)
    cb = fig.colorbar(sc, ax=ax, fraction=.03, pad=.02)
    cb.set_label(label)
    cb.ax.tick_params(colors=MUTED, labelsize=7)
    cb.outline.set_edgecolor(GRID)
    # a thin case draws inside a small part of its axes box, and the tight bounding box crops to what was drawn: at the
    # default density it would come out at a third of the pixels the figure asks for
    _save(fig, name, dpi=240 if thin else None)
    return (f"{d.n_rows} cells of the run drawn in 3-D and coloured by {label}. {extra}").strip()


def _ahmed_photoreal() -> str:
    """The Ahmed body: the wall patch of the decomposed run, merged over the four processors and rendered."""
    import pyvista as pv

    case = Path.home() / "ahmed-294" / "runs_L0" / "cases" / "val_25.0"
    procs = sorted(p for p in case.glob("processor*") if p.is_dir())
    if not procs:
        raise SystemExit(f"no processor directories under {case}")
    points, cells, values = [], [], []
    offset = 0
    for proc in procs:
        times = sorted((p.name for p in proc.iterdir() if p.is_dir() and re.fullmatch(r"[\d.]+", p.name)), key=float)
        poly, vals = _openfoam_patch(proc, "ahmed", "U", times[-1])
        points.append(np.asarray(poly.points))
        flat, i = [], 0
        while i < poly.faces.size:                     # pyvista's flat cell array: [n, i0, ..., n, j0, ...]
            n = int(poly.faces[i])
            flat.append(n)
            flat.extend(int(v) + offset for v in poly.faces[i + 1:i + 1 + n])
            i += 1 + n
        cells.extend(flat)
        values.append(vals)
        offset += poly.n_points
    body = pv.PolyData(np.vstack(points), np.asarray(cells, dtype=np.int64))
    # the four processors ship every vertex of their patch, and a face uses a few: the unused ones inflate the bounds
    # and leave the body a speck in the frame, so the surface keeps only the points it actually uses
    magnitude = np.concatenate(values)
    body.cell_data["|U| (m/s)"] = magnitude
    body = body.clean().cell_data_to_point_data()
    out = FIGDIR / "sim_openfoam_ahmed_body.png"
    FIGDIR.mkdir(parents=True, exist_ok=True)
    if _photoreal(body, "|U| (m/s)", np.asarray(body.point_data["|U| (m/s)"], float), out,
                  title="|U| (m/s)", size=(1200, 760)):
        return (f"The run's own wall patch, merged over the four processors ({body.n_points} points, "
                f"{body.n_cells} faces) and rendered with the library's photoreal path (`pp.viz` over Blender "
                f"Cycles), coloured by the velocity magnitude of the cells that own each face at the last written "
                f"time.")
    return _foam_3d("sim_openfoam_ahmed_body", "p", "kinematic pressure p/ρ (m²/s²)", FIELD,
                    "Each block of the split is one processor's subdomain; the four together are the whole run.")


def _spe10() -> str:
    import pinneapple as pp

    d = pp.datasets.load("sim_opm_spe10_model1", "summary")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.2))
    axes[0].plot(d["years"], d["fopr"], color=PINK, lw=1.4)
    axes[0].set_xlabel("years")
    axes[0].set_ylabel("field oil production rate")
    axes[0].set_title("FOPR")
    axes[1].plot(d["years"], d["wbhp"], color=PASTEL, lw=1.4)
    axes[1].set_xlabel("years")
    axes[1].set_ylabel("well bottom-hole pressure")
    axes[1].set_title("WBHP")
    fig.suptitle(f"sim_opm_spe10_model1 · {d.n_rows} report steps", color=INK, fontsize=11, fontweight="bold")
    fig.tight_layout()
    _save(fig, "sim_opm_spe10_model1")
    return (f"The run's own summary vectors over {d.n_rows} report steps: field oil production rate and well "
            f"bottom-hole pressure, parsed from the `.RSM` OPM Flow wrote.")


def _airfoil_data() -> str:
    import pinneapple as pp

    train = pp.datasets.load("airfoil_rans_cst_re4e6", "train")
    test = pp.datasets.load("airfoil_rans_cst_re4e6", "test")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.2))
    for split, colour, size in ((train, MUTED, 5), (test, PINK, 12)):
        axes[0].scatter(split["alpha_deg"], split["Cl"], s=size, color=colour, linewidths=0, label=split.split)
        axes[1].scatter(split["alpha_deg"], split["Cd"], s=size, color=colour, linewidths=0, label=split.split)
    axes[0].set_xlabel("angle of attack (deg)")
    axes[0].set_ylabel("Cl")
    axes[0].legend()
    axes[0].set_title("lift")
    axes[1].set_xlabel("angle of attack (deg)")
    axes[1].set_ylabel("Cd")
    axes[1].set_title("drag")
    axes[1].set_yscale("log")
    fig.suptitle("airfoil_rans_cst_re4e6 · 340 training runs and the 60 held-out ones", color=INK, fontsize=11,
                 fontweight="bold")
    fig.tight_layout()
    _save(fig, "airfoil_rans_cst_re4e6")
    return ("The campaign's own OpenFOAM runs: lift and drag against the angle of attack, the 340 training runs in "
            "grey behind the 60 runs on the 15 held-out shapes in pink.")


def _rover_data() -> str:
    import pinneapple as pp

    train = pp.datasets.load("rover_contact_grc1_viper", "train")
    test = pp.datasets.load("rover_contact_grc1_viper", "test")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.2))
    for split, colour, size in ((train, MUTED, 3), (test, PINK, 6)):
        axes[0].scatter(split["slip"], split["Fx_N"], s=size, color=colour, linewidths=0, label=split.split)
        axes[1].scatter(split["slip"], split["sinkage_m"] * 1000, s=size, color=colour, linewidths=0,
                        label=split.split)
    axes[0].set_xlabel("slip")
    axes[0].set_ylabel("drawbar pull Fx (N)")
    axes[0].legend()
    axes[0].set_title("traction")
    axes[1].set_xlabel("slip")
    axes[1].set_ylabel("sinkage (mm)")
    axes[1].set_title("sinkage")
    fig.suptitle("rover_contact_grc1_viper · Wong–Reece states (3600 train, 2000 held out)", color=INK, fontsize=11,
                 fontweight="bold")
    fig.tight_layout()
    _save(fig, "rover_contact_grc1_viper")
    return ("Drawbar pull and sinkage against slip, from the Wong–Reece model the wheel surrogate was fitted on; the "
            "held-out states in pink.")


FIGURES = {
    "lpm_car": lambda: _lpm_surface_3d("lpm_car", label="Ahmed body"),
    "lpm_shift_wing": lambda: _lpm_surface_3d("lpm_shift_wing", label="NASA CRM", photoreal=False),
    "lpm_airfoil": lambda: _lpm_surface("lpm_airfoil"),
    "lpm_cavity_ghia": lambda: _lpm_surface("lpm_cavity_ghia"),
    "lpm_fin": lambda: _lpm_surface("lpm_fin"),
    "lpm_nozzle": lambda: _lpm_surface("lpm_nozzle"),
    "lpm_reservoir_opm": lambda: _lpm_surface("lpm_reservoir_opm"),
    "airfoil_cst_rans_mlp": lambda: _parity("airfoil_cst_rans_mlp", "test",
                                            "The ensemble spread is what the fine-tune guard reads."),
    "heatsink_forced_mlp": lambda: _parity("heatsink_forced_mlp", "test"),
    "heatsink_natural_mlp": lambda: _parity("heatsink_natural_mlp", "test"),
    "rover_contact_grc1_viper_model": lambda: _parity("rover_contact_grc1_viper", "test"),
    "zhu_solidification_1d": _zhu_curve,
    "windfarm_fno": _windfarm,
    "sim_su2_naca0012_euler": _su2,
    "sim_calculix_pipe_param": _calculix,
    "sim_openfoam_naca0012_rans_ladder": _ladder,
    "sim_openfoam_ahmed_body": _ahmed_photoreal,
    "sim_openfoam_cht_heat_exchanger": lambda: _foam_3d(
        "sim_openfoam_cht_heat_exchanger", "T", "temperature (K)", FIELD,
        "The three regions (hot, cold and the solid wall between them) are the three blocks of the split."),
    "sim_opm_spe10_model1": _spe10,
    "airfoil_rans_cst_re4e6": _airfoil_data,
    "rover_contact_grc1_viper": _rover_data,
}


CAPTIONS = FIGDIR / "captions.json"


def build(only: list[str] | None = None) -> dict[str, tuple[Path, str]]:
    """Every figure (or the named ones), each with the caption the report prints beside it.

    The captions are written to ``docs/figures/zoo/captions.json`` so ``scripts/zoo/build_report.py`` can lay the page
    out from what is on disk -- the report is regenerated far more often than the pictures are redrawn."""
    import json

    out: dict[str, tuple[Path, str]] = {}
    for key in only or list(FIGURES):
        print(f"{key} ...", flush=True)
        caption = FIGURES[key]()
        asset = "rover_contact_grc1_viper" if key == "rover_contact_grc1_viper_model" else key
        out[key] = (FIGDIR / f"{asset}.png", caption)
    stored = json.loads(CAPTIONS.read_text()) if CAPTIONS.exists() else {}
    stored.update({("rover_contact_grc1_viper" if k == "rover_contact_grc1_viper_model" else k): c
                   for k, (_, c) in out.items()})
    CAPTIONS.write_text(json.dumps(stored, indent=1, sort_keys=True) + "\n")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", default=None, choices=list(FIGURES))
    args = ap.parse_args()
    made = build(args.only)
    total = sum(p.stat().st_size for p, _ in made.values()) / 1e6
    print(f"{len(made)} figures, {total:.1f} MB in {FIGDIR}")
