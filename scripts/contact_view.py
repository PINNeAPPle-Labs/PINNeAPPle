"""Rotate a deformed mesh, scrub frames, or save a headless snapshot."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Slider
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from pinneapple_data.schema.ppf_graph import neighbors, trajectory


def read(path):
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            return data["points"], [("hexahedron", data["cells"])], data["displacement"], "m"
    return (*trajectory(path, for_training=False), json.loads(path.read_text(encoding="utf-8"))["length_unit"])


def view(path, scale=1., save=None):
    p, blocks, u, unit = read(path)
    edges = np.stack(neighbors(len(p), blocks).nonzero(), axis=1)
    edges = edges[edges[:, 0] < edges[:, 1]]
    norm = np.linalg.norm(u, axis=-1)
    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(projection="3d")
    ax.view_init(26, -58)
    xyz = p + scale*u
    lo, hi = xyz.min((0, 1)), xyz.max((0, 1))
    span = np.maximum(hi-lo, 0.05*(hi-lo).max())
    for i, setter in enumerate([ax.set_xlim, ax.set_ylim, ax.set_zlim]):
        setter(lo[i]-0.05*span[i], hi[i]+0.05*span[i])
    ax.set_box_aspect(span)
    lines = Line3DCollection(xyz[-1][edges], cmap="viridis", linewidths=0.8)
    lines.set_clim(0, max(float(norm.max()), 1e-15))
    ax.add_collection3d(lines)
    fig.colorbar(lines, ax=ax, shrink=0.65, pad=0.17, label=f"Displacement [{unit}]")

    def update(k):
        k = int(k)
        lines.set_segments(xyz[k][edges])
        lines.set_array(norm[k][edges].mean(axis=1))
        ax.set_title(f"{path.stem}   |   sample {k+1}/{len(u)}   |   deformation ×{scale:g}")
        fig.canvas.draw_idle()

    update(len(u)-1)
    if save:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    else:
        if len(u) > 1:
            slider = Slider(fig.add_axes([.2, .06, .6, .03]), "Index", 0, len(u)-1,
                            valinit=len(u)-1, valstep=1)
            slider.on_changed(update)
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--scale", type=float, default=1.)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    view(args.path, args.scale, args.save)
