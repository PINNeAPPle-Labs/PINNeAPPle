"""One figure: the paper's Fig. 3 above, the reference regenerated here below, same nodes and axes.

The paper's figure is reproduced from its published PDF at the same scale so the eye compares like
with like. Below it, the MOC regenerated from the published parameters and the demand digitised from
Fig. 2b, the EWC with three elements per pipe, and — as the sensitivity recorded in RESULTS.md — the
same MOC with the demand opening five times faster.

    python benchmarks/industrial/ye_pipe_pinn/make_reference_figure.py --paper-figure fig3.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import network as net
import run as study

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures" / "fig_reference_vs_paper.png"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paper-figure", type=Path, required=True,
                        help="crop of the paper's Fig. 3 (nodes 1 and 4) as PNG")
    args = parser.parse_args(argv)

    network = net.seven_pipe_network()
    base = study.build_reference(network)
    fast = study.build_reference(network, demand_speed=5.0)
    ewc = study.integrate_ewc(network, base, 3)

    figure = plt.figure(figsize=(13.0, 6.4))
    grid = figure.add_gridspec(2, 2, width_ratios=[1.15, 1.0], wspace=0.22, hspace=0.35)

    left = figure.add_subplot(grid[:, 0])
    paper_image = plt.imread(args.paper_figure)
    left.imshow(paper_image, cmap="gray" if paper_image.ndim == 2 else None,
                vmin=0, vmax=1)
    left.set_axis_off()
    left.set_title("Ye et al. (2024) Fig. 3, as published\nMOC and EWC at 1, 3 and 5 elements",
                   fontsize=10, loc="left")

    for row, node in enumerate((1, 4)):
        axis = figure.add_subplot(grid[row, 1])
        axis.plot(base.time, base.heads[node], lw=1.4, color="0.15", label="MOC (this reproduction)")
        axis.plot(base.time, ewc["heads_at_node"][node], lw=1.0, ls=(0, (5, 2)), color="#0081be",
                  label="EWC, 3 elements")
        axis.plot(fast.time, fast.heads[node], lw=0.7, ls=(0, (1, 1.5)), color="#a23a00",
                  alpha=0.85, label="MOC, demand 5x faster")
        axis.set_ylim(20, 70)
        axis.set_xlim(0, 5)
        axis.grid(alpha=0.25)
        axis.set_ylabel(f"Node {node} head (m)")
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        if row == 0:
            axis.set_title("this reproduction: MOC regenerated from the published parameters,\n"
                           "demand digitised from Fig. 2b", fontsize=10, loc="left")
            axis.legend(frameon=False, fontsize=7.5, loc="upper right")
        else:
            axis.set_xlabel("Time (s)")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUT, dpi=150, bbox_inches="tight")
    plt.close(figure)
    swings = {str(node): [round(float(base.heads[node].min()), 2), round(float(base.heads[node].max()), 2)]
              for node in network.junctions}
    (HERE / "figures" / "fig_reference_vs_paper.json").write_text(
        json.dumps({"swings_m": swings,
                    "swings_fast_demand_m": {str(node): [round(float(fast.heads[node].min()), 2),
                                                         round(float(fast.heads[node].max()), 2)]
                                             for node in network.junctions}}, indent=1) + "\n",
        encoding="utf-8")
    print(f"-> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
