"""The pictures of the AirfRANS proof: one per method, plus the parities and the detection table.

Every figure is drawn from the records the runs wrote -- the coefficients, the surface pressure, the field on the
lattice and the verdict the verification layer reached -- so a picture beside a verdict is the picture of *that* run
and not a second rendering of something else. The style is the product's: near-black ground, one blue for what the
method produced, one rust for the reference it is being judged against.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

__all__ = ["INK", "BLUE", "RUST", "PAPER", "MUTED", "GREEN", "style", "method_figure", "parity_figure",
           "detection_figure", "STATUS_COLOR"]

INK = "#262626"
BLUE = "#0081be"
RUST = "#a23a00"
PAPER = "#101214"
MUTED = "#8a8f95"
GREEN = "#3f8f5a"

STATUS_COLOR = {"validated": GREEN, "review required": "#c9962b", "failed": RUST, "unvalidated": MUTED}


def style() -> None:
    """The rcParams the figures are drawn with."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": PAPER, "axes.facecolor": "#171a1d", "savefig.facecolor": PAPER,
        "text.color": "#e9ecef", "axes.labelcolor": "#c9ced4", "axes.edgecolor": "#3a4046",
        "xtick.color": "#9aa1a8", "ytick.color": "#9aa1a8", "grid.color": "#2a2f34",
        "axes.grid": True, "grid.linewidth": 0.6, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
        "legend.frameon": False, "font.family": "DejaVu Sans", "figure.dpi": 130,
    })


def _grid(record: dict, key: str, spec: dict[str, Any]) -> np.ndarray | None:
    """A recorded field as an image: the lattice is raveled x-major, so the array is (nx, ny) transposed.

    A RANS record may carry the field only where the probes landed (outside the section); it is scattered back onto
    the whole lattice using the mask the same run recorded, so every method's picture has the same shape.
    """
    field = record.get(key)
    if not field:
        return None
    values = np.asarray(field, float)
    nx, ny = int(spec["nx"]), int(spec["ny"])
    if values.size != nx * ny:
        inside = record.get("inside")
        if not inside:
            return None
        full = np.full(nx * ny, np.nan)
        mask = ~np.asarray(inside, bool)
        if mask.sum() != values.size:
            return None
        full[mask] = values
        values = full
    return values.reshape(nx, ny).T


def _streamlines(ax, record: dict, spec: dict, *, color: str = "#e9ecef") -> None:
    u = _grid(record, "u_field", spec)
    v = _grid(record, "v_field", spec)
    if u is None or v is None:
        return
    x = np.linspace(spec["x"][0], spec["x"][1], int(spec["nx"]))
    y = np.linspace(spec["y"][0], spec["y"][1], int(spec["ny"]))
    speed = np.sqrt(u ** 2 + v ** 2)
    good = np.isfinite(speed) & (speed > 1e-9)
    if good.sum() < 0.2 * speed.size:
        return
    uu, vv = np.where(good, u, np.nan), np.where(good, v, np.nan)
    with np.errstate(invalid="ignore"):
        ax.streamplot(x, y, uu, vv, density=(1.15, 1.05), color=color, linewidth=0.45, arrowsize=0.5,
                      arrowstyle="-|>", maxlength=6.0, integration_direction="both", zorder=3)


def method_figure(identity, record: dict[str, Any], truth: dict[str, float] | None,
                  judged: dict[str, Any], errors: dict[str, Any], out_png: str,
                  *, spec: dict[str, Any] | None = None) -> str:
    """One method's answer to one case: the flow it produced, its surface pressure, and the verdict it earned."""
    from matplotlib import pyplot as plt
    from matplotlib.gridspec import GridSpec

    from .airfrans_proof import LATTICE

    spec = dict(LATTICE if spec is None else spec)
    status = judged.get("status", "unvalidated")
    colour = STATUS_COLOR.get(status, MUTED)
    figure = plt.figure(figsize=(13.4, 7.6))
    grid = GridSpec(2, 3, figure=figure, width_ratios=(1.42, 1.05, 1.05), height_ratios=(1.0, 0.62),
                    hspace=0.36, wspace=0.30, left=0.05, right=0.975, top=0.855, bottom=0.10)

    # ------------------------------------------------------------------ the field
    ax = figure.add_subplot(grid[0, 0])
    cp = _grid(record, "cp_field", spec)
    if cp is not None:
        x = np.linspace(spec["x"][0], spec["x"][1], int(spec["nx"]))
        y = np.linspace(spec["y"][0], spec["y"][1], int(spec["ny"]))
        limit = float(np.nanpercentile(np.abs(cp), 98)) or 1.0
        mesh = ax.pcolormesh(x, y, np.clip(cp, -limit, limit), cmap="RdBu_r", shading="auto",
                             vmin=-limit, vmax=limit, zorder=1)
        bar = figure.colorbar(mesh, ax=ax, fraction=0.04, pad=0.012)
        bar.set_label("Cp", color="#c9ced4")
        bar.ax.yaxis.set_label_position("left")
        bar.ax.yaxis.set_ticks_position("left")
        bar.outline.set_edgecolor("#3a4046")
        _streamlines(ax, record, spec)
    loop = identity.loop(n=400, te_radius=0.0)
    ax.fill(loop[:, 0], loop[:, 1], color="#e9ecef", zorder=6, linewidth=0)
    ax.plot(loop[:, 0], loop[:, 1], color="#ffffff", linewidth=0.6, zorder=7)
    ax.set_xlim(spec["x"])
    ax.set_ylim((spec["y"][0] * 0.55, spec["y"][1] * 0.55))
    ax.set_aspect("equal")
    ax.set_xlabel("x / c")
    ax.set_ylabel("y / c")
    ax.set_title(f"{judged.get('title', judged.get('variant'))}\n{identity.case_id}", loc="left", fontsize=11)
    ax.grid(False)

    # ------------------------------------------------------------------ surface pressure
    ax = figure.add_subplot(grid[0, 1])
    cp_wall = np.asarray([v for v in record.get("cp_wall") or []], float)
    which = np.asarray(record.get("wall_upper") or [], float)
    if cp_wall.size and which.size == cp_wall.size:
        n = cp_wall.size // 2
        x = np.linspace(0.0, 1.0, n)
        ax.plot(x, cp_wall[:n], color=BLUE, linewidth=1.6, label="upper")
        ax.plot(x, cp_wall[n:], color=BLUE, linewidth=1.2, linestyle="--", label="lower")
        ax.legend(loc="upper right")
    ax.invert_yaxis()
    ax.set_xlabel("x / c")
    ax.set_ylabel("Cp")
    ax.set_title("surface pressure", loc="left", fontsize=10)

    # ------------------------------------------------------------------ coefficients against the reference
    ax = figure.add_subplot(grid[0, 2])
    names, measured, reference = [], [], []
    for key, label in (("cd", "Cd"), ("cl", "Cl"), ("cd_viscous", "Cd,v")):
        row = (errors or {}).get(key) or {}
        if row.get("measured") is None:
            continue
        names.append(label)
        measured.append(row["measured"])
        reference.append(row.get("reference") or 0.0)
    if names:
        index = np.arange(len(names))
        ax.bar(index - 0.2, measured, width=0.38, color=BLUE, label="this method")
        ax.bar(index + 0.2, reference, width=0.38, color=RUST, label="AirfRANS")
        ax.set_xticks(index, names)
        ax.axhline(0.0, color="#3a4046", linewidth=0.8)
        for i, (m, r) in enumerate(zip(measured, reference, strict=True)):
            if r:
                ax.text(i, min(0.0, min(measured)) - 0.10 * max(abs(v) for v in measured + reference),
                        f"{abs(m - r) / abs(r) * 100:.1f} %", ha="center", fontsize=8.4, color="#e9ecef")
        ax.legend(loc="upper left")
    ax.set_title("coefficients against the release", loc="left", fontsize=10)

    # ------------------------------------------------------------------ every check, and whether it ran
    ax = figure.add_subplot(grid[1, 0])
    ax.axis("off")
    checks = judged.get("checks", [])
    ax.text(0.0, 1.02, "the checks the layer ran", transform=ax.transAxes, color="#c9ced4", fontsize=9.4,
            fontweight="bold", va="bottom")
    for i, check in enumerate(checks[:9]):
        y = 0.90 - i * 0.105
        passed = check.get("passed")
        mark = "—" if passed is None else ("ok" if passed else "FAIL")
        colour = MUTED if passed is None else (GREEN if passed else RUST)
        ax.text(0.0, y, f"{check['check_id']}", transform=ax.transAxes, color="#d7dbdf", fontsize=8.4,
                va="center", family="DejaVu Sans Mono")
        ax.text(0.72, y, mark, transform=ax.transAxes, color=colour, fontsize=8.4, va="center",
                fontweight="bold", family="DejaVu Sans Mono")
        ax.text(0.80, y, str(check.get("category", ""))[:10], transform=ax.transAxes, color=MUTED, fontsize=7.6,
                va="center")

    # ------------------------------------------------------------------ the verdict
    ax = figure.add_subplot(grid[1, 1:])
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0.0, 0.0), 1.0, 1.0, transform=ax.transAxes, facecolor="#141719",
                               edgecolor=colour, linewidth=1.6, zorder=0))
    ax.text(0.03, 0.82, status.upper(), transform=ax.transAxes, color=colour, fontsize=16, fontweight="bold")
    reason = (judged.get("reason") or "")[:260]
    ax.text(0.03, 0.62, reason, transform=ax.transAxes, color="#d7dbdf", fontsize=8.6, wrap=True, va="top")
    checks = [c for c in judged.get("checks", []) if c.get("passed") is False]
    failed = ", ".join(c["check_id"] for c in checks) or "none"
    ax.text(0.03, 0.24, f"checks that failed: {failed}", transform=ax.transAxes, color=RUST, fontsize=8.6)
    assumption = (record.get("profile") or {}).get("assumption", "")
    ax.text(0.03, 0.12, f"assumes: {assumption}"[:150], transform=ax.transAxes, color=MUTED, fontsize=8.2)

    figure.text(0.055, 0.945, "AirfRANS verification", color="#e9ecef", fontsize=15, fontweight="bold")
    figure.text(0.055, 0.905, f"one case, one method, one verdict   ·   Re = {identity.reynolds:.2e}"
                              f"   ·   α = {identity.aoa_deg:.2f}°   ·   section {identity.designation}",
                color=MUTED, fontsize=9)
    figure.savefig(out_png, dpi=150, facecolor=PAPER)
    plt.close(figure)
    return out_png


def parity_figure(rows: list[dict[str, Any]], out_png: str, *, tolerance_pct: float) -> str:
    """Measured against the release, one marker per case and method, on both coefficients."""
    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(11.2, 5.2))
    colours = [BLUE, "#5bb4d6", "#c9962b", RUST, "#8a6fb0"]
    for ax, quantity, label in zip(axes, ("cd", "cl"), ("Cd", "Cl"), strict=True):
        values = []
        for i, row in enumerate(rows):
            points = np.asarray([[r[quantity]["measured"], r[quantity]["reference"]]
                                 for r in row["errors"].values()
                                 if r.get(quantity, {}).get("measured") is not None], float)
            if not len(points):
                continue
            values.append(points)
            ax.scatter(points[:, 1], points[:, 0], s=34, color=colours[i % len(colours)],
                       label=row["variant"], alpha=0.9, edgecolor="none")
        if values:
            allp = np.vstack(values)
            low = float(min(allp.min(), 1e-3)) * 0.7
            high = float(allp.max()) * 1.4
            ax.plot([low, high], [low, high], color="#5a6167", linewidth=0.9, zorder=0)
            ax.fill_between([low, high], [low * (1 - tolerance_pct / 100), high * (1 - tolerance_pct / 100)],
                            [low * (1 + tolerance_pct / 100), high * (1 + tolerance_pct / 100)],
                            color="#2a2f34", alpha=0.55, zorder=0)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(low, high)
            ax.set_ylim(low, high)
        ax.set_xlabel(f"{label} measured by the AirfRANS release")
        ax.set_ylabel(f"{label} produced by the method")
        ax.set_title(f"{label}: the band is ±{tolerance_pct:.0f} %", loc="left", fontsize=10)
        ax.legend(loc="upper left", fontsize=8)
    figure.suptitle("Every method against the release, case by case", x=0.02, ha="left", fontsize=13,
                    fontweight="bold")
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(out_png, dpi=150, facecolor=PAPER)
    plt.close(figure)
    return out_png


def detection_figure(table: dict[str, Any], out_png: str) -> str:
    """What the accuracy alone would have said, next to what the verification layer said."""
    from matplotlib import pyplot as plt

    rows = table["rows"]
    figure, ax = plt.subplots(figsize=(11.6, 0.95 * len(rows) + 2.0))
    ax.axis("off")
    columns = ["method", "mean |ΔCd|", "mean |ΔCl|", "accuracy alone", "verification layer"]
    widths = [0.40, 0.12, 0.12, 0.17, 0.19]
    x = np.cumsum([0.0] + widths[:-1])
    for xi, name in zip(x, columns, strict=True):
        ax.text(xi, 1.0, name.upper(), transform=ax.transAxes, color=MUTED, fontsize=8.6, va="bottom")
    for i, row in enumerate(rows):
        y = 1.0 - (i + 1) * (0.82 / max(len(rows), 1)) - 0.02
        ax.add_patch(plt.Rectangle((0.0, y - 0.035), 1.0, 0.075, transform=ax.transAxes,
                                   facecolor="#171a1d" if i % 2 == 0 else "#131619", edgecolor="none", zorder=0))
        ax.text(x[0], y, row["title"], transform=ax.transAxes, fontsize=9.4, color="#e9ecef", va="center")
        ax.text(x[1], y, f"{row['mean_cd_error_pct']:.1f} %", transform=ax.transAxes, fontsize=9.4,
                color="#e9ecef", va="center")
        ax.text(x[2], y, f"{row['mean_cl_error_pct']:.1f} %", transform=ax.transAxes, fontsize=9.4,
                color="#e9ecef", va="center")
        verdict = "would accept" if row["accuracy_says_valid"] else "would reject"
        ax.text(x[3], y, verdict, transform=ax.transAxes, fontsize=9.4,
                color=GREEN if row["accuracy_says_valid"] else RUST, va="center")
        status = row["layer_status"]
        ax.text(x[4], y, status, transform=ax.transAxes, fontsize=9.6, fontweight="bold",
                color=STATUS_COLOR.get(status, MUTED), va="center")
    figure.text(0.02, 0.965, "The same answers, judged twice", fontsize=13, fontweight="bold", color="#e9ecef")
    figure.text(0.02, 0.92, f"tolerance declared before any run: {table['tolerance_pct']:.0f} % on Cd and on Cl",
                fontsize=9, color=MUTED)
    figure.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.04)
    figure.savefig(out_png, dpi=150, facecolor=PAPER)
    plt.close(figure)
    return out_png
