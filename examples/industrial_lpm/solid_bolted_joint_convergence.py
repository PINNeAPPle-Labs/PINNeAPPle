"""Native spatial convergence, including stress extrapolation sensitivity."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.external_solvers.calculix.contact.solid_bolted_joint import (
    SolidBoltConfig,
)

from .solid_bolted_joint import audit_native, simulate_native


def study(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = SolidBoltConfig()
    results = {}
    for label, conf in (
        ("coarse", replace(c, theta_cells=12, plate_radial_cells=2, shank_radial_cells=1)),
        ("medium", c),
        (
            "fine",
            replace(c, theta_cells=24, plate_radial_cells=4, shank_radial_cells=3, axial_cells=3),
        ),
    ):
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
        results[label] = audit_native(
            folder / label / "native_fields.npz", {}, {}, q, y, config=conf
        )
        (folder / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    sensitivity = {}
    for k, limit in (
        ("shaft_force_n", 0.03),
        ("clamp_force_n", 0.01),
        ("final_pull_reaction_n", 0.03),
        ("max_plate_slip_m", 0.05),
        ("preload_contact_peak_pa", 0.1),
    ):
        vals = [results[v][k] for v in ("coarse", "medium", "fine")]
        diff = abs(vals[2] - vals[1]) / max(abs(vals[2]), 1e-30)
        sensitivity[k] = {
            "values": vals,
            "relative_medium_fine": diff,
            "limit": limit,
            "pass": bool(diff <= limit),
        }
    (folder / "sensitivity.json").write_text(
        json.dumps(sensitivity, indent=2, allow_nan=False) + "\n"
    )
    return results, sensitivity


def plot(folder, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    folder = Path(folder)
    with (
        np.load(folder / "geometry.npz", allow_pickle=False) as g,
        np.load(folder / "native_fields.npz", allow_pickle=False) as a,
    ):
        x = g["vertices_m"] * 1000
        tri = g["surface_triangles"]
        q = a["query_m"] * 1000
        fig = plt.figure(figsize=(11, 5))
        ax = fig.add_subplot(121, projection="3d")
        ax.add_collection3d(
            Poly3DCollection(
                x[tri], facecolor="steelblue", edgecolor="k", linewidth=0.12, alpha=0.28
            )
        )
        ax.auto_scale_xyz(*x.T)
        ax.set_box_aspect(np.ptp(x, axis=0))
        ax.set_title("Native solid fastener and holed plates")
        ax = fig.add_subplot(122, projection="3d")
        pp = ax.scatter(*q.T, c=a["final_contact_pressure_pa"] / 1e6, cmap="inferno", s=14)
        ax.add_collection3d(
            Poly3DCollection(x[tri], facecolor="lightgrey", edgecolor="none", alpha=0.06)
        )
        ax.auto_scale_xyz(*x.T)
        ax.set_box_aspect(np.ptp(x, axis=0))
        fig.colorbar(pp, ax=ax, shrink=0.7, label="Native contact pressure (MPa)")
        ax.set_title("Interface contact, not certification")
        fig.tight_layout()
        fig.savefig(output, dpi=150)
        plt.close(fig)
