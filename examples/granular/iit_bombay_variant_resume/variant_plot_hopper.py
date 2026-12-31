# SPDX-License-Identifier: Apache-2.0
"""Render scientific (not generated) plots from actual LAMMPS trajectory frames."""

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib
import numpy as np
from pinneapple_simulation.granular.iit_bombay_hopper import (
    ANGLE_DEG,
    DEPTH,
    DT,
    HEIGHT,
    jfm_reference,
    read_dump,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("folder", type=Path)
p.add_argument("--phase", choices=["startup", "measurement"], required=True)
p.add_argument("--files", nargs="+", default=None)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
folder = a.folder
out = a.out
out.mkdir(parents=True, exist_ok=True)
meta = json.loads((folder / "hopper-config.json").read_text())
variant_plan = json.loads((folder / "variant_plan.json").read_text())
opening = meta["case"]["opening_mm"] * 0.001
if a.files:
    files = [folder / f for f in a.files]
else:
    files = [
        folder
        / ("warmup_trajectory.dump" if a.phase == "startup" else "trajectory.dump")
    ]
# Preserve only fully read/validated snapshots. Live writer may have one trailing partial frame.
frames = {}
for path in files:
    try:
        for step, data in read_dump(path):
            if len(data) != meta["case"]["particles"]:
                raise ValueError("particle loss")
            if step in frames and not np.array_equal(frames[step], data):
                raise ValueError(f"inconsistent duplicate at step {step}")
            frames[step] = data
    except (ValueError, EOFError, StopIteration) as err:
        if a.phase != "startup" or not any(
            v in str(err).lower()
            for v in (
                "truncated",
                "empty",
                "could not convert",
                "invalid literal",
                "unexpected dump section",
            )
        ):
            raise
        print(f"ignoring incomplete startup tail {path}: {err}", file=sys.stderr)
if not frames:
    raise SystemExit("no complete frames")
steps = sorted(frames)
if a.phase == "startup":
    # Last validated frame only; do not average changing diameter across growth.
    steps = [steps[-1]]
full = (
    a.phase == "measurement"
    and steps[0] == 0
    and steps[-1] == meta["case"]["steps"]
    and len(steps) >= 2
    and (folder / "final.dump").exists()
)
if a.phase == "measurement" and not full:
    raise SystemExit("measurement incomplete: no steady comparison")
half = opening / 2
theta_w = math.radians(ANGLE_DEG)
xmax = half + HEIGHT * math.tan(theta_w)
# 2mm square bins, centered x=0 with equal limits; geometry is physical.
binw = 0.002
nx = 2 * math.ceil(xmax / binw)
ny = math.ceil(HEIGHT / binw)
xe = np.linspace(-nx * binw / 2, nx * binw / 2, nx + 1)
ye = np.linspace(0, ny * binw, ny + 1)
xx, yy = np.meshgrid((xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2, indexing="ij")
inside = (np.abs(xx) <= half + yy * np.tan(theta_w)) & (yy <= HEIGHT)
counts = np.zeros((nx, ny))
sumvy = np.zeros_like(counts)
sumvx = np.zeros_like(counts)
coverage = np.zeros_like(counts)
rs = np.array([4.15, 4.75, 5.55, 6.55, 8.55, 11.55, 17.55]) / 100
th = np.linspace(0, theta_w, 11)
rvsum = np.zeros((len(rs), 10))
rvc = np.zeros_like(rvsum)
sampling = []
# Project near-front beads to emulate the paper's camera observation; solid area fraction
# is a documented rasterized geometric proxy, not optical segmentation.
ss = 12
px = binw / ss
for step in steps:
    d = frames[step]
    x, y, z = d[:, 1:4].T
    vx, vy, vz = d[:, 4:7].T
    diam = d[:, 7]
    front = (DEPTH / 2 - z) <= diam
    sampling.append(int(front.sum()))
    counts += np.histogram2d(x[front], y[front], bins=(xe, ye))[0]
    sumvy += np.histogram2d(x[front], y[front], bins=(xe, ye), weights=-vy[front])[0]
    sumvx += np.histogram2d(x[front], y[front], bins=(xe, ye), weights=vx[front])[0]
    raster = Image.new("1", (nx * ss, ny * ss))
    draw = ImageDraw.Draw(raster)
    for xi, yi, di in zip(x[front], y[front], diam[front]):
        cx = (xi - xe[0]) / px
        cy = yi / px
        rr = di / (2 * px)
        draw.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), fill=1)
    pix = np.asarray(raster, dtype=np.uint8)
    coverage += pix.reshape(ny, ss, nx, ss).mean(axis=(1, 3)).T
    ro = np.hypot(x, y + half / math.tan(theta_w))
    ang = np.abs(np.arctan2(x, y + half / math.tan(theta_w)))
    rv = -(vx * x + vy * (y + half / math.tan(theta_w))) / np.maximum(ro, 1e-15)
    near = (DEPTH / 2 - np.abs(z)) <= diam
    for k, R in enumerate(rs):
        for j in range(10):
            m = near & (np.abs(ro - R) < 0.001) & (ang >= th[j]) & (ang < th[j + 1])
            rvc[k, j] += m.sum()
            rvsum[k, j] += rv[m].sum()
with np.errstate(divide="ignore", invalid="ignore"):
    vy_plot = np.where((counts > 0) & inside, sumvy / counts * 100, np.nan)
    vx_plot = np.where((counts > 0) & inside, sumvx / counts * 100, np.nan)
    rv_plot = np.where(rvc > 0, rvsum / rvc * 100, np.nan)
    phi = np.where(inside, coverage / len(steps), np.nan)
fig, axes = plt.subplots(1, 3, figsize=(12.8, 6.0), constrained_layout=True)
for ax, field, cmap, title, vmin, vmax, label in [
    (axes[0], vy_plot, "turbo", r"Downward velocity $-v_y$", None, None, "cm/s"),
    (
        axes[1],
        vx_plot,
        "RdBu_r",
        r"Horizontal velocity $v_x$",
        -max(1e-9, np.nanmax(abs(vx_plot))),
        max(1e-9, np.nanmax(abs(vx_plot))),
        "cm/s",
    ),
    (axes[2], phi, "viridis", r"Projected area fraction (proxy)", 0, 1, "fraction"),
]:
    im = ax.pcolormesh(
        xe * 100, ye * 100, field.T, cmap=cmap, vmin=vmin, vmax=vmax, shading="flat"
    )
    ax.plot(
        np.array([-half, -xmax]) * 100, np.array([0, HEIGHT]) * 100, color="black", lw=1
    )
    ax.plot(
        np.array([half, xmax]) * 100, np.array([0, HEIGHT]) * 100, color="black", lw=1
    )
    ax.set_ylim(0, HEIGHT * 100)
    ax.set_aspect("equal")
    ax.set_xlabel("x [cm]")
    ax.set_ylabel("height above outlet [cm]")
    ax.set_title(title, fontsize=12)
    fig.colorbar(im, ax=ax, label=label, shrink=0.75)
stage = (
    "ALTERNATE RETURN BOUNDARY — MEASUREMENT / REVIEW"
    if full
    else "ALTERNATE RETURN BOUNDARY — WARMUP ONLY"
)
time_note = (
    f"fresh warmup elapsed {(steps[-1] - variant_plan['warmup_start']) * DT:.4f}s; "
    if a.phase == "startup"
    else ""
)
fig.suptitle(
    f"IIT Bombay 25 mm | DEM 120,000 particles | {stage}\n{time_note}step(s) {steps[0]:,}–{steps[-1]:,}; {len(steps)} frame(s); bins 2 mm",
    fontsize=13,
)
fig.savefig(out / "velocity_phi_maps.png", dpi=180)
plt.close(fig)
fig, ax = plt.subplots(figsize=(8, 5.6), constrained_layout=True)
for k, R in enumerate(rs):
    ax.plot(
        np.rad2deg((th[:-1] + th[1:]) / 2),
        rv_plot[k],
        marker="o",
        label=f"{R * 100:.2f} cm",
    )
ax.set_xlabel("Radial angle [°]")
ax.set_ylabel("Inward radial velocity [cm/s]")
ax.grid(alpha=0.3)
ax.legend(title="Radius")
ax.set_title(
    f"Radial profiles | {stage}\nJFM Fig. 23 sampling radii; measured markers not digitized"
)
fig.savefig(out / "radial_profiles.png", dpi=180)
plt.close(fig)
last = frames[steps[-1]]
fig, ax = plt.subplots(figsize=(7.5, 8), constrained_layout=True)
m = (DEPTH / 2 - last[:, 3]) <= last[:, 7]
c = np.linalg.norm(last[m, 4:7], axis=1) * 100
ax.scatter(
    last[m, 1] * 100,
    last[m, 2] * 100,
    c=c,
    s=2,
    cmap="turbo",
    edgecolors="none",
    rasterized=True,
)
ax.plot(
    np.array([-half, -xmax]) * 100, np.array([0, HEIGHT]) * 100, color="black", lw=1.5
)
ax.plot(
    np.array([half, xmax]) * 100, np.array([0, HEIGHT]) * 100, color="black", lw=1.5
)
ax.set_aspect("equal")
ax.set_xlabel("x [cm]")
ax.set_ylabel("Height [cm]")
elapsed = (
    steps[-1] - (variant_plan["warmup_start"] if a.phase == "startup" else 0)
) * DT
ax.set_title(
    f"Actual DEM grain centers | {stage}\nelapsed = {elapsed:.6f} s; near-front layer"
)
fig.colorbar(ax.collections[0], ax=ax, shrink=0.75, label="speed [cm/s]")
fig.savefig(out / "granular_state.png", dpi=180)
plt.close(fig)
ref = jfm_reference()
fig, ax = plt.subplots(figsize=(8, 5.2), constrained_layout=True)
ax.errorbar(
    [r["opening_mm"] for r in ref["rows"]],
    [r["mass_flow_kg_s"] for r in ref["rows"]],
    yerr=[r["digitization_half_width_kg_s"] for r in ref["rows"]],
    fmt="s",
    label="Measured JFM Fig. 19(a), digitized",
    color="tab:blue",
)
flux = None
if full:
    i0 = frames[steps[0]]
    lf = next(read_dump(folder / "final.dump"))[1]
    if not np.array_equal(lf[:, 7:9], i0[:, 7:9]):
        raise ValueError("measurement mass/diameter mismatch")
    if (
        abs(lf[:, 8].sum() - meta["initial_target_mass_kg"])
        / meta["initial_target_mass_kg"]
        > 1e-9
    ):
        raise ValueError("target mass mismatch")
    flux = float(np.dot(i0[:, 9] - lf[:, 9], lf[:, 8]) / (steps[-1] * DT))
    ax.scatter(
        meta["case"]["opening_mm"],
        flux,
        marker="D",
        c="tab:red",
        s=90,
        label="Alternate return DEM (REVIEW; not exact paper)",
    )
else:
    ax.text(
        0.03,
        0.92,
        "DEM result not yet available",
        transform=ax.transAxes,
        va="top",
        fontsize=11,
        weight="bold",
    )
ax.set_xlabel("Outlet width [mm]")
ax.set_ylabel("Mass discharge [kg/s]")
ax.legend()
ax.grid(alpha=0.3)
ax.set_title(
    "Experimental reference | DOI 10.1017/jfm.2025.11066\nDigitization bound, not instrument uncertainty"
)
fig.savefig(out / "mass_flow_compare.png", dpi=180)
plt.close(fig)
report = {
    "phase": a.phase,
    "scope": "explicit alternate top-return reflection sensitivity only, not exact paper reproduction",
    "qualification": "REVIEW",
    "complete_measurement": full,
    "snapshot_steps": steps,
    "front_grain_counts": sampling,
    "mass_flow_kg_s": flux,
    "reference_25mm_kg_s": ref["exact_25mm_kg_s"],
    "frame_count": len(steps),
    "fields": "DEM native velocities; projected area proxy from near-front discs, 2mm bins (12x12 raster supersampling); no guessed raw data",
    "source_files": [str(f.name) for f in files],
    "source_DOI": ref["doi"],
}
(out / "figure-provenance.json").write_text(json.dumps(report, indent=2) + "\n")
print(report)
