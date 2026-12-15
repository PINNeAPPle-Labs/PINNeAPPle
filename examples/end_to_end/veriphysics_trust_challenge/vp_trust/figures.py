"""The two-dimensional figures of the challenge, drawn from the numbers the stages wrote.

Every figure reads the values the checks produced -- a field, an error, a status -- and draws them; none of them
computes a result of its own, so a figure beside a verdict is the figure of that verdict and not a second rendering of
it. The palette is the house one (``#12161b`` ground, ``#0081be`` for what the evidence supports, ``#a23a00`` for what
it contradicts, amber for what it does not reach). The tokens are the CHORDIQ site's own, taken from ``brand``: the
near-black ground, the teal accent, the amber signal, and Archivo for every label.
"""
from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

from . import brand, config, volume  # noqa: E402

GROUND, INK, MUTED = brand.INK, brand.TEXT, brand.DIM
BLUE, RUST, AMBER, GREEN, GRID = brand.TEAL, brand.AMBER, brand.AMBER, brand.OK, brand.LINE

__all__ = ["style", "design_plan", "parity", "error_bars", "field_panels", "wake_panels", "residual_panels",
           "checks_heatmap", "checks_matrix_film", "domain_film", "fault_curves", "domain_map", "save", "cmap"]


def style() -> None:
    brand.mpl_fonts()
    plt.rcParams.update({
        "figure.facecolor": GROUND, "axes.facecolor": GROUND, "savefig.facecolor": GROUND,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GRID, "xtick.color": MUTED,
        "ytick.color": MUTED, "grid.color": GRID, "axes.grid": True, "grid.alpha": 0.35,
        "font.size": 10, "axes.titlesize": 11.5, "axes.titleweight": "bold",
        "legend.frameon": False, "legend.fontsize": 9,
    })


def save(fig, name: str) -> str:
    os.makedirs(config.FIGURES, exist_ok=True)
    path = os.path.join(config.FIGURES, name)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return path


def cmap(name: str) -> LinearSegmentedColormap:
    if name == "speed":
        return LinearSegmentedColormap.from_list("speed", ["#062421", "#0d5a54", BLUE, brand.TEAL_BRIGHT,
                                                           "#e8fbf8"])
    if name == "vorticity":
        return LinearSegmentedColormap.from_list("vort", [brand.TEAL, brand.TEAL_BRIGHT, brand.INK3,
                                                           brand.AMBER, brand.AMBER_BRIGHT])
    if name == "error":
        return LinearSegmentedColormap.from_list("err", [brand.INK3, "#5c3a12", RUST, brand.AMBER_BRIGHT])
    return LinearSegmentedColormap.from_list("cp", [brand.TEAL, brand.TEAL_BRIGHT, brand.TEXT,
                                                     brand.AMBER_BRIGHT, brand.AMBER])


# ── the plan ─────────────────────────────────────────────────────────────────────────────────────────────
def design_plan(models_json: dict, designs: dict[str, dict], scenarios_json: dict | None = None) -> str:
    style()
    sp = models_json["dataset"]["split"]
    fig = plt.figure(figsize=(11, 7.0))
    ax = fig.add_subplot(111, projection="3d")
    for split, color in (("train", BLUE), ("val", AMBER), ("test", GREEN)):
        ids = [i for i in sp.get(split, []) if i in designs]
        if ids:
            P = np.array([(designs[i]["slant_deg"], designs[i]["clearance"], designs[i]["speed"]) for i in ids])
            ax.scatter(P[:, 0], P[:, 1], P[:, 2], s=52, c=color, label=f"{split} ({len(ids)})", depthshade=False,
                       edgecolor=GROUND, linewidth=0.5)
    if scenarios_json:
        for key, d in scenarios_json.items():
            p = d["params"]
            color = GREEN if d["state"] == "APPROVED" else (RUST if d["state"] == "REJECTED" else AMBER)
            ax.scatter([p["slant_deg"]], [p["clearance"]], [p["speed"]], s=260, marker="*", c=color,
                       edgecolor=INK, linewidth=0.7, depthshade=False)
            ax.text(p["slant_deg"], p["clearance"], p["speed"] + 4.5, key, color=INK, fontsize=11, weight="bold")
    ax.set_xlabel("slant angle (deg)")
    ax.set_ylabel("clearance (m)")
    ax.set_zlabel("speed (m/s)")
    ax.set_title("The measured design space, and the three questions", loc="left")
    ax.view_init(elev=20, azim=-58)
    ax.legend(loc="upper left")
    return save(fig, "design_plan.png")


def parity(models_json: dict) -> str:
    style()
    test = models_json["test"]
    ids = sorted(test, key=lambda i: test[i]["A"]["cd_ref"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, key, color in ((axes[0], "A", BLUE), (axes[1], "B", RUST)):
        ref = [test[i][key]["cd_ref"] for i in ids]
        pred = [test[i][key]["cd_pred"] for i in ids]
        lo, hi = min(ref) * 0.94, max(ref) * 1.06
        ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls="--")
        ax.scatter(ref, pred, s=70, c=color, edgecolor=INK, linewidth=0.5, zorder=3)
        for rid, x, y in zip(ids, ref, pred, strict=False):
            ax.annotate(rid.replace("val_", "").rstrip("0").rstrip(".") + "°", (x, y), textcoords="offset points",
                        xytext=(6, 5), color=MUTED, fontsize=8)
        ax.set_title(f"Model {key}: drag on the held-out slant sweep", loc="left")
        ax.set_xlabel("CD, OpenFOAM reference")
        ax.set_ylabel("CD, surrogate")
    return save(fig, "parity_cd.png")


def error_bars(models_json: dict) -> str:
    style()
    test = models_json["test"]
    ids = sorted(test)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharex=True)
    x = np.arange(len(ids))
    for ax, key, title in ((axes[0], "cd_error", "Drag coefficient CD"), (axes[1], "field", "Speed field (relative L2)")):
        for m, color in (("A", BLUE), ("B", RUST)):
            vals = [test[i][m][key] for i in ids]
            ax.bar(x + (0.2 if m == "B" else -0.2), vals, width=0.38, color=color, label=f"model {m}")
        ax.set_title(f"{title}: designs the model never saw", loc="left")
        ax.set_xticks(x, [i.replace("val_", "").rstrip("0").rstrip(".") + "°" for i in ids])
        ax.set_ylabel("relative error")
        ax.legend()
    return save(fig, "errors_held_out.png")


# ── fields on the symmetry plane ─────────────────────────────────────────────────────────────────────────
def _plane(lat: volume.Lattice, values: np.ndarray, inside: np.ndarray) -> np.ndarray:
    g = np.asarray(values, float).reshape(lat.shape)
    g = np.where(np.asarray(inside, bool).reshape(lat.shape), np.nan, g)
    return g[:, 0, :].T                       # (z, x) on the symmetry plane


def field_panels(lat: volume.Lattice, rows: Sequence[tuple[str, Any]], *, kind: str = "speed",
                 name: str = "field_panels.png", title: str = "", unit: str = "m/s") -> str:
    """Rows of (label, FieldCase): the field on the symmetry plane, and its difference from the first row."""
    style()
    fig, axes = plt.subplots(len(rows), 2, figsize=(13, 3.1 * len(rows)),
                             gridspec_kw={"width_ratios": [1.4, 1]}, squeeze=False)
    vmax = 0.0
    arrays = []
    for _label, case in rows:
        if kind == "speed":
            vals = volume.speed(case.U)
        else:
            vals = np.asarray(case.cp, float) if case.cp is not None else np.zeros(1)
        arrays.append(vals)
        vmax = max(vmax, float(np.nanpercentile(np.abs(vals), 97)))
    for i, ((label, case), vals) in enumerate(zip(rows, arrays, strict=False)):
        ax = axes[i, 0]
        g = _plane(lat, vals, case.inside) if vals.size == lat.points.shape[0] else None
        if g is None:
            ax.axis("off")
            continue
        norm = TwoSlopeNorm(0.0, -vmax, vmax) if kind == "vorticity" else None
        im = ax.pcolormesh(lat.xs, lat.zs, g, cmap=cmap(kind), norm=norm, vmin=None if norm else 0,
                           vmax=None if norm else vmax, shading="auto")
        ax.set_title(label, loc="left")
        ax.set_aspect("equal")
        ax.set_ylabel("z (m)")
        if i == len(rows) - 1:
            ax.set_xlabel("x (m)")
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01, label=unit)
        ax2 = axes[i, 1]
        if i == 0:
            ax2.axis("off")
            ax2.text(0.02, 0.5, "the independent reference\n(OpenFOAM, same design)", color=MUTED, va="center",
                     fontsize=10)
            continue
        err = np.abs(g - _plane(lat, arrays[0], rows[0][1].inside))
        im2 = ax2.pcolormesh(lat.xs, lat.zs, err, cmap=cmap("error"), vmin=0,
                             vmax=float(np.nanpercentile(err, 99)) or 1.0, shading="auto")
        ax2.set_title(f"|error| — mean {float(np.nanmean(err)):.3g} {unit}", loc="left")
        ax2.set_aspect("equal")
        ax2.set_xlabel("x (m)")
        fig.colorbar(im2, ax=ax2, fraction=0.04, pad=0.01, label=unit)
    if title:
        fig.suptitle(title, x=0.02, ha="left", fontsize=12.5)
    return save(fig, name)


def residual_panels(lat: volume.Lattice, rows: Sequence[tuple[str, dict, Any]], name: str = "residual_maps.png") -> str:
    """Continuity residual on the symmetry plane, one panel per answer."""
    style()
    fig, axes = plt.subplots(1, len(rows), figsize=(4.6 * len(rows), 3.6), sharey=True, squeeze=False)
    for ax, (label, res, _case) in zip(axes[0], rows, strict=False):
        vmax = float(np.nanpercentile(np.abs(res["div"]), 98)) or 1.0
        im = ax.pcolormesh(lat.xs, lat.zs, res["div"].T, cmap="coolwarm", norm=TwoSlopeNorm(0.0, -vmax, vmax),
                           shading="auto")
        ax.set_title(f"{label}\ndiv(u) / |grad u| = {res['relative']:.3f}", loc="left")
        ax.set_xlabel("x (m)")
        ax.set_aspect("equal")
    axes[0][0].set_ylabel("z (m)")
    fig.colorbar(im, ax=axes[0].tolist(), fraction=0.02, pad=0.01, label="div(u) (1/s)")
    return save(fig, name)


# ── the decision ────────────────────────────────────────────────────────────────────────────────────────
def checks_heatmap(scenarios_json: dict) -> str:
    from matplotlib.colors import ListedColormap

    style()
    cols = [k for k in ("A", "B", "C") if k in scenarios_json]
    names: list[str] = []
    for c in cols:
        for r in scenarios_json[c]["report"]["results"]:
            if r["name"] not in names:
                names.append(r["name"])
    value = np.zeros((len(names), len(cols)))
    text = [["" for _ in cols] for _ in names]
    for j, c in enumerate(cols):
        by = {r["name"]: r for r in scenarios_json[c]["report"]["results"]}
        for i, n in enumerate(names):
            r = by.get(n)
            st = r["status"] if r else "not run"
            value[i, j] = {"pass": 1.0, "warning": 0.5, "fail": 0.0, "not run": -1.0}[st]
            v, tol = (r["value"], r["threshold"]) if r else (None, None)
            if v is not None and not np.isfinite(v):
                v = None
            text[i][j] = ("—" if v is None else f"{v:.3g}") + ("" if tol is None else f" / {tol:.3g}")
            if r and r["status"] == "not run":
                text[i][j] = "not run"
    fig, ax = plt.subplots(figsize=(7.8, 0.54 * len(names) + 1.9))
    ax.imshow(value, cmap=ListedColormap([GROUND, RUST, AMBER, BLUE]), vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols)), [f"Model {c}\n{scenarios_json[c]['state']}" for c in cols])
    ax.set_yticks(range(len(names)), names)
    for i in range(len(names)):
        for j in range(len(cols)):
            ax.text(j, i, text[i][j], ha="center", va="center", color=INK, fontsize=8.5)
    ax.grid(False)
    ax.set_title("The battery: value / threshold, coloured by status", loc="left")
    return save(fig, "checks_heatmap.png")


def checks_matrix_film(scenarios_json: dict, required: Sequence[str] | None = None) -> str:
    """The battery, cut for a film frame: the checks a decision rests on, two answers, and nothing else.

    ``checks_heatmap`` is the figure of record -- every check, every model, the values and their thresholds. This is
    the same battery with the *required* checks only, drawn at the size a 1080p frame can read. The rows it leaves out
    are exactly the ones the contract does not require (they could not run on a prediction at all), so nothing is
    hidden: a check that did not run belongs in the report, not in a nine-second shot where it reads as a defect.
    """
    from matplotlib.patches import FancyBboxPatch

    style()
    plt.rcParams.update({"font.size": 14})
    cols = [k for k in ("A", "B") if k in scenarios_json]
    results = {c: [r for r in scenarios_json[c]["report"]["results"] if r["status"] != "not run"] for c in cols}
    names = [n for n in (required or [r["name"] for r in results[cols[0]]])]
    labels = [n.split("/")[-1].replace("_", " ") for n in names]

    fig, ax = plt.subplots(figsize=(12.8, 8.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, len(names) + 2.1)
    ax.axis("off")
    top = len(names) + 1.15
    for j, c in enumerate(cols):
        x = 0.46 + j * 0.27
        ax.text(x + 0.10, top, f"MODEL {c}", ha="center", va="bottom", fontsize=17, fontweight="bold", color=INK)
        ax.text(x + 0.10, top - 0.36, scenarios_json[c]["state"], ha="center", va="bottom", fontsize=12.5,
                color=MUTED)
    for i, name in enumerate(names):
        y = len(names) - i - 0.45
        ax.text(0.015, y + 0.34, labels[i], ha="left", va="center", fontsize=15, color=INK)
        for j, c in enumerate(cols):
            r = {x["name"]: x for x in results[c]}.get(name)
            if r is None:
                continue
            st = r["status"]
            colour = {"pass": BLUE, "warning": AMBER, "fail": RUST}.get(st, GRID)
            x = 0.46 + j * 0.27
            ax.add_patch(FancyBboxPatch((x, y), 0.20, 0.68, boxstyle="round,pad=0.0,rounding_size=0.03",
                                        linewidth=0, facecolor=colour, alpha=0.92 if st != "fail" else 0.96))
            v, tol = r.get("value"), r.get("threshold")
            txt = "—" if v is None or not np.isfinite(float(v)) else f"{float(v):.3g}"
            ax.text(x + 0.10, y + 0.42, txt, ha="center", va="center", fontsize=13, color="#ffffff",
                    fontweight="bold")
            if tol is not None:
                ax.text(x + 0.10, y + 0.16, f"limit {float(tol):.3g}", ha="center", va="center", fontsize=10,
                        color="#ffffff", alpha=0.78)
    path = os.path.join(config.FIGURES, "checks_matrix_film.png")
    os.makedirs(config.FIGURES, exist_ok=True)
    fig.savefig(path, dpi=170, transparent=True, bbox_inches="tight")   # it floats on the film frame, no card edge
    plt.close(fig)
    return path


def domain_film(models_json: dict, scenarios_json: dict) -> str:
    """The domain rule as a film card: how much measured company each answer has, against the minimum the rule asks.

    A check that could not reach the evidence is not a failure of the model, it is the absence of proof -- so the card
    shows the count and the threshold and says so, in the same three-row voice as the matrix.
    """
    from matplotlib.patches import FancyBboxPatch

    style()
    space = config.load()["design_space"]
    radius = float(models_json["domain_rule"]["radius"])
    pts = np.array([[float(v["params"][k]) for k in ("slant_deg", "clearance", "speed")]
                    for v in models_json["loo"].values()], float)
    lo = np.array([space[k][0] for k in ("slant_deg", "clearance", "speed")], float)
    hi = np.array([space[k][1] for k in ("slant_deg", "clearance", "speed")], float)
    pts = (pts - lo) / (hi - lo)

    cols = [k for k in ("A", "B", "C") if k in scenarios_json]
    counts, colours = [], []
    for c in cols:
        q = np.array([float(scenarios_json[c]["params"][k]) for k in ("slant_deg", "clearance", "speed")])
        q = (q - lo) / (hi - lo)
        n = int(np.sum(np.linalg.norm(pts - q, axis=1) <= radius))
        counts.append(n)
        colours.append({"APPROVED": BLUE, "REJECTED": RUST}.get(scenarios_json[c]["state"], AMBER))

    fig, ax = plt.subplots(figsize=(12.8, 6.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, len(cols) + 0.9)
    ax.axis("off")
    ax.text(0.015, len(cols) + 0.42, "measured designs within one design spacing", ha="left", va="bottom",
            fontsize=15, color=MUTED)
    ax.text(0.985, len(cols) + 0.42, "the rule asks for 2", ha="right", va="bottom", fontsize=13, color=MUTED)
    for i, (c, n, colour) in enumerate(zip(cols, counts, colours, strict=False)):
        y = len(cols) - i - 0.85
        ax.text(0.015, y + 0.34, f"MODEL {c}", ha="left", va="center", fontsize=17, fontweight="bold", color=INK)
        ax.text(0.985, y + 0.34, f"{n}", ha="right", va="center", fontsize=30, fontweight="bold", color=colour)
        ax.add_patch(FancyBboxPatch((0.015, y), 0.97, 0.16, boxstyle="round,pad=0.0,rounding_size=0.02",
                                    linewidth=0, facecolor=GRID))
        fill = min(1.0, n / 6.0)
        if fill > 0:
            ax.add_patch(FancyBboxPatch((0.015, y), 0.97 * fill, 0.16,
                                        boxstyle="round,pad=0.0,rounding_size=0.02",
                                        linewidth=0, facecolor=colour, alpha=0.95))
        ax.plot([0.015 + 0.97 / 3] * 2, [y - 0.05, y + 0.21], color=INK, lw=2.0)
        ax.text(0.015 + 0.97 / 3, y + 0.28, "2", ha="center", va="bottom", fontsize=11, color=INK)
    path = os.path.join(config.FIGURES, "domain_film.png")
    os.makedirs(config.FIGURES, exist_ok=True)
    fig.savefig(path, dpi=170, transparent=True, bbox_inches="tight")
    plt.close(fig)
    return path


def fault_curves(faults: dict) -> str:
    style()
    rows = faults["rows"]
    kinds = sorted({r["kind"] for r in rows if r["kind"] != "clean"})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    for ax, key, title in ((axes[0], "detected", "any check"), (axes[1], "physics_fired", "a physics check alone")):
        for k in kinds:
            sub = [r for r in rows if r["kind"] == k]
            xs = [r["intensity"] for r in sub]
            ys = [100.0 if (r[key] if key == "detected" else bool(r.get(key))) else 0.0 for r in sub]
            ax.plot(xs, ys, marker="o", ms=5, label=k)
        ax.set_xscale("log")
        ax.set_xlabel("perturbation intensity")
        ax.set_title(f"detected by {title}", loc="left")
        ax.set_ylim(-8, 108)
    axes[0].set_ylabel("% of the perturbed cases")
    axes[0].legend(loc="lower right")
    fig.suptitle("What the checks see in a controlled perturbation of a good prediction", x=0.02, ha="left",
                 fontsize=12)
    return save(fig, "fault_detection.png")


def domain_map(models_json: dict, scenarios_json: dict) -> str:
    style()
    loo = models_json["loo"]
    pairs = (("slant_deg", "speed"), ("slant_deg", "clearance"), ("clearance", "speed"))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.0))
    sc = None
    for ax, (a, b) in zip(axes, pairs, strict=False):
        P = np.array([(v["params"][a], v["params"][b], v["cd_error"]) for v in loo.values()])
        sc = ax.scatter(P[:, 0], P[:, 1], c=np.clip(P[:, 2], 0, 0.35), cmap="magma", s=56, edgecolor=INK,
                        linewidth=0.4)
        for key, d in scenarios_json.items():
            p = d["params"]
            ax.scatter([p[a]], [p[b]], s=250, marker="*",
                       c=GREEN if d["state"] == "APPROVED" else (RUST if d["state"] == "REJECTED" else AMBER),
                       edgecolor=INK, zorder=5)
            ax.annotate(key, (p[a], p[b]), textcoords="offset points", xytext=(8, 6), color=INK, fontsize=10,
                        weight="bold")
        ax.set_xlabel(a.replace("_", " "))
        ax.set_ylabel(b.replace("_", " "))
    if sc is not None:
        fig.colorbar(sc, ax=axes.tolist(), fraction=0.015, pad=0.01, label="held-out CD error of model A")
    fig.suptitle("Held-out error of model A across the measured space, and where the three queries sit", x=0.02,
                 ha="left", fontsize=12)
    return save(fig, "domain_map.png")


def wake_panels(lat: volume.Lattice, rows: Sequence[tuple[str, Any]], *, x_station: float = 1.25,
                name: str = "wake_vorticity.png", title: str = "") -> str:
    """Streamwise vorticity on the cross-flow plane behind the body: the two counter-rotating vortices the slant sheds.

    The plane is real data from the 3-D field (a lattice plane), not an extrusion of a 2-D result.
    """
    style()
    i = int(np.argmin(np.abs(lat.xs - x_station)))
    fig, axes = plt.subplots(1, len(rows), figsize=(4.4 * len(rows), 3.7), sharey=True, squeeze=False)
    vmax = 0.0
    planes = []
    ys = None
    for _label, case in rows:
        om = volume.vorticity(lat, case.U)
        ys = om["ys"]
        plane = np.asarray(om["wx"][i], float)
        planes.append(plane)
        vmax = max(vmax, float(np.nanpercentile(np.abs(plane), 98)))
    for ax, (label, _case), plane in zip(axes[0], rows, planes, strict=False):
        im = ax.pcolormesh(ys, lat.zs, plane.T, cmap=cmap("vorticity"), norm=TwoSlopeNorm(0.0, -vmax, vmax),
                           shading="auto")
        ax.set_title(label, loc="left")
        ax.set_xlabel("y (m)")
        ax.set_aspect("equal")
    axes[0][0].set_ylabel("z (m)")
    fig.colorbar(im, ax=axes[0].tolist(), fraction=0.02, pad=0.01, label="streamwise vorticity wx (1/s)")
    if title:
        fig.suptitle(title, x=0.02, ha="left", fontsize=12.5)
    return save(fig, name)
