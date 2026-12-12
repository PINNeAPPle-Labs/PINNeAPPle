"""Visual audit, not a comparison against released raw author data."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# Pixel calibration of the publisher's Figure 4 resampled to a fixed audit grid.
# Per panel: crop y limits; two ticks at 60 and 40 m, respectively.
PANELS = [(2, 78, 229, 111, 175), (3, 306, 457, 337, 413), (5, 536, 685, 570, 629)]
X0, X1 = 72, 1094


def trace(rgb, lo, hi, y60, y40):
    red, green, blue = np.moveaxis(rgb[lo:hi, X0:X1+1].astype(int), -1, 0)
    mask = (red < 130) & (blue > red + 60) & (green > red + 10) & (blue > 110)
    xy = [(i, np.median(np.flatnonzero(mask[:, i]))+lo) for i in range(mask.shape[1]) if mask[:, i].any()]
    x, y = np.asarray(xy).T
    return 5*x/(X1-X0), 60 - 20*(y-y60)/(y40-y60), len(x)/mask.shape[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("figure", type=Path, help="Publisher's gr4_lrg.jpg")
    p.add_argument("--out", type=Path, default=Path("out"))
    args = p.parse_args()
    src = Image.open(args.figure).convert("RGB")
    im = np.asarray(src.resize((1100, round(1100*src.height/src.width)), Image.Resampling.LANCZOS))
    assert im.shape[0] in (747, 748, 749, 750), "unexpected publisher figure crop"
    with np.load(args.out / "reference.npz", allow_pickle=False) as arr:
        t, h = arr["time_s"], arr["heads_m"]
    fig, axes = plt.subplots(3, sharex=True, figsize=(8.2, 7.1), layout="constrained")
    metrics = {}
    for ax, (node, *cal) in zip(axes, PANELS):
        tp, hp, coverage = trace(im, *cal)
        assert coverage > 0.80
        estimate = np.interp(tp, t, h[:, node-1])
        metrics[str(node)] = {
            "pixel_trace_coverage": coverage, "approx_rmse_vs_figure_m": float(np.sqrt(np.mean((hp-estimate)**2))),
            "published_figure_head_range_m": [float(hp.min()), float(hp.max())],
            "generated_head_range_m": [float(h[:, node-1].min()), float(h[:, node-1].max())],
        }
        ax.plot(tp, hp, label="Published MOC (digitized Fig. 4)", color="#515966", linestyle="--", linewidth=1.1)
        ax.plot(t[::8], h[::8,node-1], label="Independent MOC (approx. orifice)", color="#147c78", linewidth=1.7)
        ax.set(title=f"Node {node} (held out)", ylabel="Head (m)", ylim=(20, 75))
        ax.grid(alpha=.19)
    axes[0].legend(loc="lower right", fontsize=8)
    axes[-1].set(xlabel="Time (s)", xlim=(0, 5))
    fig.suptitle("Seven-pipe transient: numerical stability does not imply paper agreement")
    fig.savefig(args.out / "figure4_audit.svg")
    (args.out / "figure4_audit.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
