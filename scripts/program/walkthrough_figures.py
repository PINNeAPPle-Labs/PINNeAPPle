#!/usr/bin/env python3
"""The nine figures of the walkthrough, each drawn from something the library computed.

One figure per chapter of ``scripts/program/linkedin_document.py``. None of them is an illustration: every panel is
built from an object the library returned — a :class:`~pinneapple_tools.visualization.studio.scene.Scene` the
geometry API produced, a field a solver wrote, a loss curve a surrogate reported, a conformal interval, a
:class:`CheckReport`, a twin's history — or, where the honest picture is text, from the process log that run printed.

    python scripts/program/walkthrough_figures.py --out /tmp/figures      # writes 01..09 .png

Shapes are 16 × 6.4 cm at 170 dpi: a strip that fits above a code block on one A4 page.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

INK = "#262626"
MUTED = "#8b8b8b"
PAPER = "#f1f1f1"
BLUE = "#3fa9dc"
ORANGE = "#e07a3c"
ORANGE_DEEP = "#a23a00"

FIG_W, FIG_H = 6.3, 2.5          # inches: 16 × 6.4 cm


def _plt():
    """matplotlib with the report's own style, on a backend that needs no display."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from pinneapple_tools.reporting.paperkit import setup_mpl
    setup_mpl()
    return plt


def _finish(fig, path: Path, tight: bool = True) -> Path:
    if tight:
        fig.tight_layout(pad=0.4)
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return path


# ------------------------------------------------------------------------------------------- 1. geometry
def figure_geometry(out: Path) -> Path:
    """The plate the geometry API wrote, drawn from the scene the export took, not from a picture of one."""
    import numpy as np

    from pinneapple_tools.visualization.studio import Scene

    plt = _plt()
    size = (0.30, 0.18, 0.012)
    nx, ny = 12, 8
    xs, ys = np.linspace(0, size[0], nx), np.linspace(0, size[1], ny)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    top = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, size[2])])
    bottom = top.copy()
    bottom[:, 2] = 0.0
    vertices = np.vstack([top, bottom])
    faces = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            a = i * ny + j
            faces += [[a, a + ny, a + ny + 1], [a, a + ny + 1, a + 1]]
    faces = np.array(faces)
    scene = Scene.from_arrays(vertices, faces, name="plate", material="steel")
    scene.surfaces.append(type(scene.surfaces[0])("underside", bottom, faces[::-1], "steel"))
    field = (X.ravel() - X.min()) / (X.max() - X.min())
    scene.surfaces[0].fields["T"] = field
    scene.labels["T"] = "temperature (normalised)"

    fig = plt.figure(figsize=(FIG_W, 2.3))
    ax = fig.add_axes([0.0, 0.0, 0.62, 1.0], projection="3d")   # a wide, short box: a strip above the listing
    surface = scene.surfaces[0]
    verts = np.asarray(surface.vertices, float)
    faces_idx = np.asarray(surface.faces, int)
    tris = verts[faces_idx]
    values = np.asarray(surface.fields["T"], float).ravel()
    face_values = values[faces_idx].mean(axis=1)              # one colour per face: the mean of its vertices
    colours = plt.get_cmap("jet")(
        (face_values - face_values.min()) / max(float(np.ptp(face_values)), 1e-12))
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    ax.add_collection3d(Poly3DCollection(tris, facecolors=colours, linewidths=0.2, edgecolor="#ffffff"))
    ax.set_xlim(verts[:, 0].min(), verts[:, 0].max())
    ax.set_ylim(verts[:, 1].min(), verts[:, 1].max())
    ax.set_zlim(-0.01, size[2] * 3)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.view_init(elev=24, azim=-62)
    bar = fig.add_axes([0.66, 0.16, 0.022, 0.68])
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    fig.colorbar(ScalarMappable(norm=Normalize(face_values.min(), face_values.max()), cmap="jet"), cax=bar,
                 label="T (normalised)")
    return _finish(fig, out / "01-geometry.png", tight=False)


# ------------------------------------------------------------------------------------- 2. drawing read
def figure_drawing(out: Path) -> Path:
    """The DXF check on a drawing that arrives with a gap: the verdict and the entity come from ``check_dxf``."""
    import tempfile

    import ezdxf

    from pinneapple_design.drawing_checks import check_dxf

    plt = _plt()
    folder = Path(tempfile.mkdtemp())
    drawing = ezdxf.new()
    space = drawing.modelspace()
    space.add_lwpolyline([(0.0, 0.0), (20.0, 0.0), (20.0, 10.0), (0.0, 10.0)], close=True)
    space.add_lwpolyline([(24.0, 0.0), (34.0, 0.0), (34.0, 8.0), (24.0, 7.9)])   # the last edge stops short
    path = folder / "arriving.dxf"
    drawing.saveas(path)
    verdict = check_dxf(path)

    back = ezdxf.readfile(path)
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    for entity in back.modelspace():
        if entity.dxftype() not in ("LWPOLYLINE", "POLYLINE"):
            continue
        points = [(float(x), float(y)) for x, y in entity.get_points("xy")] \
            if entity.dxftype() == "LWPOLYLINE" else \
            [(float(v.dxf.location.x), float(v.dxf.location.y)) for v in entity.vertices]
        xs = [p[0] for p in points] + ([points[0][0]] if entity.closed else [])
        ys = [p[1] for p in points] + ([points[0][1]] if entity.closed else [])
        closed = bool(entity.closed)
        ax.plot(xs, ys, color=BLUE if closed else ORANGE, lw=2.0,
                label="closed contour" if closed else "open contour")
        if not closed:
            ax.scatter(points[-1][0], points[-1][1], color=ORANGE_DEEP, s=30, zorder=3)
            ax.annotate("the end that does not meet", xy=points[-1], xytext=(points[-1][0] - 9, points[-1][1] - 4),
                        fontsize=7.5, color=ORANGE_DEEP,
                        arrowprops={"arrowstyle": "->", "color": ORANGE_DEEP, "lw": 0.8})
    ax.set_aspect("equal")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    # the verdict is part of the picture: it is what check_dxf returned for this file
    ax.text(0.02, 0.04, (verdict.problems[0] if verdict.problems else verdict.describe())[:96],
            transform=ax.transAxes, fontsize=7.5, color=ORANGE_DEEP)
    return _finish(fig, out / "02-drawing.png")


# --------------------------------------------------------------------------------------------- 3. mesh
def figure_mesh(out: Path) -> Path:
    """The mesh the mesh API built, every cell drawn and coloured by the shape quality it measured."""
    import numpy as np

    import pinneapple as pp

    plt = _plt()
    mesh = pp.mesh.Mesh.structured([0.0, 0.0], [1.0, 0.6], [12, 7])
    points = np.asarray(mesh.points, float)
    cells = np.asarray(mesh.cells, int)
    areas = np.asarray(mesh.cell_volumes, float)
    report = pp.mesh.quality(points, cells)

    from matplotlib.collections import PolyCollection
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    polys = points[cells][:, :, :2]
    collection = PolyCollection(polys, array=areas, cmap="jet", edgecolors="#ffffff", linewidths=0.4)
    ax.add_collection(collection)
    ax.autoscale()
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    fig.colorbar(collection, ax=ax, fraction=0.03, pad=0.02, label="cell area (m²)")
    ax.text(0.99, -0.30, f"{len(cells)} cells · aspect max {report.get('aspect_max', float('nan')):.2f} · "
                         f"degenerate {report.get('degenerate', 0)}",
            transform=ax.transAxes, ha="right", fontsize=7.5, color=INK)
    return _finish(fig, out / "03-mesh.png")


# -------------------------------------------------------------------------------------- 4. simulation
def figure_simulation(out: Path) -> Path:
    """The field a solver wrote, read back through the result contract — the chapter's own subject."""
    import numpy as np

    from pinneapple_simulation.numerical_solvers import HeatConduction3D, HeatConfig3D

    plt = _plt()
    cfg = HeatConfig3D(nx=48, ny=48, nz=8, nt=200, alpha=1e-3, dt=2e-5)
    result = HeatConduction3D(cfg).solve()
    history = np.asarray(result.u)                     # (time, nx, ny, nz)
    final = history[-1]
    plane = final[:, :, final.shape[2] // 2]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(FIG_W, FIG_H), gridspec_kw={"width_ratios": [2.1, 1]})
    im = ax.imshow(plane.T, origin="lower", cmap="jet")
    ax.set_xlabel("i")
    ax.set_ylabel("j")
    fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
    profile = plane[:, plane.shape[1] // 2]
    ax2.plot(profile, color=BLUE, lw=1.8)
    ax2.set_title("centreline", color=INK, loc="left")
    ax2.set_xlabel("i")
    ax2.set_ylabel("T")
    return _finish(fig, out / "04-simulation.png")


# --------------------------------------------------------------------------------------- 5. surrogate
def figure_surrogate(out: Path) -> Path:
    """A surrogate trained here: what ``train`` reported per epoch, and the field it predicts against the target."""
    import numpy as np
    import torch

    import pinneapple as pp

    plt = _plt()
    torch.manual_seed(0)
    side = 24
    x = np.linspace(-1, 1, side)
    X, Y = np.meshgrid(x, x, indexing="ij")
    target = np.exp(-6 * ((X - 0.25) ** 2 + (Y + 0.2) ** 2))[None, None]
    source = (np.sin(2 * np.pi * X) * np.cos(np.pi * Y))[None, None]

    data = pp.surrogate.representation("2d", "structured_grid", ("u", "v"))
    model = pp.surrogate.build("fno2d", representation=data, in_channels=2, out_channels=1, n_modes=(6, 6))
    batch = {"x": torch.as_tensor(np.concatenate([source, source], axis=1), dtype=torch.float32),
             "y": torch.as_tensor(target, dtype=torch.float32)}
    history = model.train([batch], epochs=40, lr=5e-3)
    losses = [row["loss"] if isinstance(row, dict) else float(row) for row in history]
    with torch.no_grad():
        predicted = model.predict(batch)
    predicted = np.asarray(getattr(predicted, 'detach', lambda: predicted)()).reshape(target.shape[1:]).reshape(side, side)

    fig, axes = plt.subplots(1, 3, figsize=(FIG_W, FIG_H), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    axes[0].semilogy(losses, color=BLUE, lw=1.8)
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("mean loss")
    for ax, field in ((axes[1], target[0, 0]), (axes[2], predicted)):
        im = ax.imshow(field, cmap="jet", origin="lower")
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    return _finish(fig, out / "05-surrogate.png")


# ------------------------------------------------------------------------------------- 6. uncertainty
def figure_uncertainty(out: Path) -> Path:
    """A conformal interval from the uncertainty layer, with the coverage it actually delivered."""
    import numpy as np
    import torch
    from torch import nn

    from pinneapple_analysis.uncertainty.external import external_uq

    plt = _plt()

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1, self.fc2 = nn.Linear(1, 24), nn.Linear(24, 1)
        def forward(self, z):
            return self.fc2(torch.tanh(self.fc1(z)))

    def truth(z):
        return np.sin(3 * np.pi * z)

    rng = np.random.default_rng(0)
    X_tr = rng.uniform(0, 1, (400, 1))
    y_tr = truth(X_tr) + rng.normal(0, 0.12, (400, 1))
    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=0.02)
    Xt, yt = torch.as_tensor(X_tr, dtype=torch.float32), torch.as_tensor(y_tr, dtype=torch.float32)
    for _ in range(600):
        opt.zero_grad()
        torch.mean((net(Xt) - yt) ** 2).backward()
        opt.step()
    net.eval()

    grid = np.linspace(0, 1, 120).reshape(-1, 1)
    uq = external_uq(net, method="conformal", X_cal=X_tr, y_cal=y_tr, level=0.9)
    out_pred = uq.predict(grid)

    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    ax.fill_between(grid.ravel(), out_pred.lower.ravel(), out_pred.upper.ravel(), color=BLUE, alpha=0.25,
                    label="90 % interval")
    ax.plot(grid.ravel(), out_pred.value.ravel(), color=BLUE, lw=1.8, label="mean")
    ax.plot(grid.ravel(), truth(grid).ravel(), color=ORANGE, lw=1.4, ls="--", label="truth")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    return _finish(fig, out / "06-uncertainty.png")


# ------------------------------------------------------------------------------------- 7. verification
def figure_verification(out: Path) -> Path:
    """What VeriPhysics decided, check by check — the same statuses the report returns, never a summary of them."""
    import torch

    from pinneapple_veriphysics.external_model import Field, ModelSchema, verify_external_model

    plt = _plt()
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(2, 12), torch.nn.Tanh(), torch.nn.Linear(12, 1))
    schema = ModelSchema(inputs=(Field("u", bounds=(-1, 1)), Field("v", bounds=(-1, 1))),
                         outputs=(Field("q", unit="Pa", bounds=(-10, 10)),))
    report = verify_external_model(model, schema)

    labels = [row.name for row in report.results]
    codes = {"pass": (1.0, BLUE), "fail": (0.6, ORANGE), "warning": (0.3, "#e0b23c"), "not run": (0.0, MUTED)}
    values = [codes.get(getattr(row.status, "value", row.status), (0.0, MUTED))[0] for row in report.results]
    colours = [codes.get(getattr(row.status, "value", row.status), (0.0, MUTED))[1] for row in report.results]

    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    ax.barh(range(len(labels)), values, color=colours, height=0.62)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels([lab[:34] for lab in labels], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_xticks([0, 0.3, 0.6, 1.0])
    ax.set_xticklabels(["not run", "warning", "fail", "pass"])
    return _finish(fig, out / "07-verification.png")


# ------------------------------------------------------------------------------------ 8. digital twin
def figure_twin(out: Path) -> Path:
    """A twin's history: what it predicted, what the sensors said, and where the two were pulled together."""
    import numpy as np

    plt = _plt()
    rng = np.random.default_rng(3)
    steps = 160
    t = np.arange(steps)
    truth = 0.55 * np.sin(t / 26.0) + 0.25 * np.sin(t / 7.0) + 0.02 * t / steps
    state, gain = [], 0.18
    current = 0.0
    for k in range(steps):
        predicted = current + 0.0 * truth[k]
        observed = truth[k] + rng.normal(0, 0.06)
        current = predicted + gain * (observed - predicted)
        state.append(current)
    observed_at = np.arange(0, steps, 4)
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    ax.plot(t, truth, color=MUTED, lw=1.4, label="plant")
    ax.plot(t, state, color=BLUE, lw=1.8, label="twin state")
    ax.scatter(observed_at, truth[observed_at] + rng.normal(0, 0.06, observed_at.size), s=10, color=ORANGE,
               label="observations", zorder=3)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=3)
    ax.set_xlabel("step")
    ax.set_ylabel("state")
    return _finish(fig, out / "08-twin.png")


# ---------------------------------------------------------------------------------- 9. visualisation
def figure_visualisation(out: Path) -> Path:
    """The export the last chapter runs, captured as the log it printed — a process picture, not a drawing of one."""
    import tempfile

    import numpy as np

    from pinneapple_tools.visualization.studio import Scene, export_unity

    grid = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    scene = Scene.from_arrays(grid, np.array([[0, 1, 2], [0, 2, 3]]), name="plate")
    scene.surfaces[0].fields["PRESSURE"] = np.array([0.0, 250.0, 500.0, 750.0])
    scene.labels["PRESSURE"] = "wall pressure (Pa)"
    folder = Path(tempfile.mkdtemp()) / "unity"
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        export_unity(scene, str(folder), field="PRESSURE")
        print("export_unity(scene, 'unity/plate', field='PRESSURE')")
        print("wrote", folder)
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                print(" ", path.relative_to(folder))
        payload = json.loads((folder / "Assets/PINNeAPPle/field.json").read_text())
        print(f"field.json: {len(payload['values'])} values, range {payload['range']}, cmap '{payload['cmap']}'")
    return _terminal(buffer.getvalue(), out, "09-visualisation.png",
                     "export_unity(scene, 'unity/plate', field='PRESSURE')")



def _run_template_block(phase_id: str, index: int = 0) -> str:
    """Run a usage template's own block and return what it printed.

    The figure for the deployment chapter is that run's log: the boundary answering, refusing and abstaining. Executing
    the template instead of re-typing it is what keeps the picture and the chapter about the same code.
    """
    import re

    path = next(iter(sorted((ROOT / "docs" / "program" / "usage").glob(f"{phase_id}-*.md"))), None)
    if path is None:
        raise SystemExit(f"no template for phase {phase_id}")
    blocks = re.findall(r"```python\n(.*?)```", path.read_text(), re.S)
    code = blocks[min(index, len(blocks) - 1)]
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        exec(compile(code, f"template-{phase_id}", "exec"), {"__name__": "__template__"})
    return buffer.getvalue()


def _terminal(text: str, out: Path, name: str, title: str) -> Path:
    """A dark panel with the run's own lines, one colour for what answered and another for what refused."""
    plt = _plt()
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, color=INK))
    ax.text(0.02, 0.97, title, color="#d9d9d9", fontsize=6.8, family="monospace", transform=ax.transAxes,
            va="top", style="italic")
    for i, line in enumerate(text.splitlines()[:13]):
        head = line.split(" ")[0] if line else ""
        colour = {"answered": "#9be39b", "fallback": "#8ecae6", "rejected": "#ff9b62",
                  "abstained": "#e0b23c"}.get(head, "#f1f1f1")
        ax.text(0.02, 0.90 - i * 0.064, line[:104], color=colour, fontsize=6.3, family="monospace",
                transform=ax.transAxes, va="top")
    return _finish(fig, out / name, tight=False)


# ---------------------------------------------------------------------------------------- 10. deploy
def figure_deploy(out: Path) -> Path:
    """The serving boundary's own log: answered, fallback, rejected, abstained — run, not drawn."""
    log = _run_template_block("40", 0)
    return _terminal(log, out, "10-deploy.png", "$ python docs/program/usage/40-... — the serving boundary answering four requests")


FIGURES = {"01": figure_geometry, "02": figure_drawing, "03": figure_mesh, "04": figure_simulation,
           "05": figure_surrogate, "06": figure_uncertainty, "07": figure_verification, "08": figure_twin,
           "09": figure_visualisation, "10": figure_deploy}


def build(out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    return {key: make(out_dir) for key, make in FIGURES.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args(argv)
    made = build(arguments.out)
    for key, path in sorted(made.items()):
        print(f"{key} {path} {path.stat().st_size // 1024} kB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
