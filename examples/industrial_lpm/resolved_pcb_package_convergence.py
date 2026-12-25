"""Native 3D layered PCB convergence and actual cell-field visualization."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.resolved_pcb_package import (
    ResolvedPCBConfig,
    column_reference,
)

from .resolved_pcb_package import audit_native, simulate_native


def study(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = ResolvedPCBConfig()
    results = {}
    # Three genuine 3D spatial resolutions: 1,2,3 subdivisions in every dimension.
    for name, n in (("coarse", 1), ("medium", 2), ("fine", 3)):
        conf = replace(c, xy_refine=n, z_refine=n)
        _, _, q, y = simulate_native({}, {}, folder / name, config=conf)
        d = audit_native(folder / name / "native_fields.npz", {}, {}, q, y, config=conf)
        d["column_reference"] = column_reference(conf)
        results[name] = d
        (folder / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    metrics = {}
    for key, limit in (
        ("junction_left_rise_k", 0.03),
        ("junction_right_rise_k", 0.03),
        ("board_peak_rise_k", 0.03),
        ("top_loss_w", 0.03),
        ("bottom_loss_w", 0.03),
    ):
        vals = []
        for name in ("coarse", "medium", "fine"):
            d = results[name]
            if key.startswith("junction"):
                v = d["junction_mean_k"][0 if "left" in key else 1] - c.ambient_k
            elif key == "board_peak_rise_k":
                v = d["board_peak_k"] - c.ambient_k
            else:
                v = d[key]
            vals.append(v)
        diff = abs(vals[2] - vals[1]) / max(abs(vals[2]), 1e-30)
        metrics[key] = {
            "values": vals,
            "relative_medium_fine": diff,
            "limit": limit,
            "pass": bool(diff <= limit),
        }
    (folder / "sensitivity.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    return results, metrics


def plot(native_path, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with np.load(native_path, allow_pickle=False) as r:
        q = r["query_m"] * 1000
        T = r["temperature_k"] - 273.15
        mat = r["material"][r["material"] > 0]
        fig = plt.figure(figsize=(12, 6))
        a = fig.add_subplot(121, projection="3d")
        pts = a.scatter(*q.T, c=T, s=3, cmap="inferno")
        a.set_box_aspect(np.ptp(q, axis=0) * np.array([1, 1, 8]))
        a.set_title("Actual native cell temperature (z exaggerated)")
        fig.colorbar(pts, ax=a, shrink=0.6, label="Temperature (°C)")
        a = fig.add_subplot(122, projection="3d")
        for i, name in (
            (1, "FR4"),
            (2, "copper"),
            (3, "solder"),
            (4, "die attach"),
            (5, "silicon"),
            (6, "mold"),
        ):
            a.scatter(*q[mat == i].T, s=3, label=name, alpha=0.65)
        a.set_box_aspect(np.ptp(q, axis=0) * np.array([1, 1, 8]))
        a.set_title("Actual material cells (z exaggerated)")
        a.legend(fontsize=8)
        for a in fig.axes[:2]:
            if hasattr(a, "set_zlabel"):
                a.set_xlabel("x (mm)")
                a.set_ylabel("y (mm)")
                a.set_zlabel("z (mm)")
        fig.tight_layout()
        fig.savefig(output, dpi=160)
        plt.close(fig)
