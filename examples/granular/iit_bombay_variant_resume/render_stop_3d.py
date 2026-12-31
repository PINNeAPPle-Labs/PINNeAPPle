# SPDX-License-Identifier: Apache-2.0
"""Render actual all-grain centers in their true-scale quasi-2D 3D envelope."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("checkpoint_state", type=Path)
p.add_argument("out", type=Path)
a = p.parse_args()
n = np.load(a.checkpoint_state)
d = n["data"]
step = int(n["step"])
assert d.shape == (120000, 10) and np.isfinite(d).all()
speed = np.linalg.norm(d[:, 4:7], axis=1) * 100
x, y, z = d[:, 1:4].T
fig = plt.figure(figsize=(8, 9), facecolor="#08141f", layout="constrained")
ax = fig.add_subplot(111, projection="3d", facecolor="#08141f")
sc = ax.scatter(
    x * 100,
    z * 100,
    y * 100,
    c=speed,
    s=0.8,
    cmap="turbo",
    linewidths=0,
    alpha=0.88,
    depthshade=False,
    rasterized=True,
)
H = 38.5
half = 1.25
w = half + H * np.tan(np.deg2rad(20))
for dep in (-0.6, 0.6):
    for sign in (-1, 1):
        ax.plot(
            [sign * half, sign * w], [dep, dep], [0, H], c="#96bdce", lw=1.5, alpha=0.8
        )
for sign in (-1, 1):
    ax.plot([sign * half] * 2, [-0.6, 0.6], [0, 0], c="#96bdce", lw=1.5)
    ax.plot([sign * w] * 2, [-0.6, 0.6], [H, H], c="#96bdce", lw=1.5)
ax.set(xlim=(-w, w), ylim=(-1, 1), zlim=(0, H), xlabel="x [cm]", zlabel="height [cm]")
ax.set_yticks([])
ax.set_box_aspect((2 * w, 2, H))
ax.view_init(elev=14, azim=-69)
ax.tick_params(colors="#d0e5ee", labelsize=8)
ax.xaxis.label.set_color("#d0e5ee")
ax.zaxis.label.set_color("#d0e5ee")
for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
    axis.pane.set_facecolor("#08141f")
    axis.pane.set_edgecolor("#304a5a")
    axis._axinfo["grid"]["color"] = (0.14, 0.23, 0.3, 0.35)
ax.set_title(
    f"IIT Bombay 25 mm | 120,000 actual DEM grain centers\nALTERNATE RETURN BOUNDARY · WARMUP ONLY\nCheckpoint: step {step:,} / {(step - 612000) * 1.2e-6:.4f} s fresh warmup\nTrue hopper thickness: 1.2 cm",
    color="white",
    fontsize=12,
    pad=15,
)
c = fig.colorbar(sc, ax=ax, shrink=0.57, pad=0.12)
c.set_label("Grain speed [cm/s]", color="#d0e5ee")
c.ax.tick_params(colors="#d0e5ee")
fig.savefig(a.out, dpi=180, facecolor=fig.get_facecolor())
plt.close(fig)
