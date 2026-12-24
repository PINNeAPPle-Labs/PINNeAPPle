"""Native finite coupon mesh and air-box sensitivity; actual field plot."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.finite_eddy_coupon import (
    EddyCouponConfig,
    skin_depth_reference,
)

from .finite_eddy_coupon import audit_native, simulate_native


def study(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = EddyCouponConfig()
    results = {}
    cases = {}
    for label, n in (("coarse", 1), ("medium", 2), ("fine", 3)):
        cases["mesh_" + label] = replace(c, refinement=n)
    for label, extent in (("coarse", 3.0), ("medium", 4.5), ("fine", 6.0)):
        cases["air_" + label] = replace(c, refinement=2, air_extent_ratio=extent)
    for label, conf in cases.items():
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
        results[label] = audit_native(
            folder / label / "native_fields.npz", {}, {}, q, y, config=conf
        )
        if label.startswith("mesh"):
            results[label]["skin_depth_reference"] = skin_depth_reference(conf, 8 * conf.refinement)
        (folder / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    metrics = {}
    for kind in ("mesh", "air"):
        metrics[kind] = {}
        for key, limit in (
            ("delta_impedance_abs_ohm", 0.03),
            ("recess_contrast_abs_ohm", 0.05),
            ("joule_power_w", 0.03),
        ):
            vals = [results[kind + "_" + level][key] for level in ("coarse", "medium", "fine")]
            diff = abs(vals[2] - vals[1]) / max(abs(vals[2]), 1e-30)
            metrics[kind][key] = {
                "values": vals,
                "relative_medium_fine": diff,
                "limit": limit,
                "pass": bool(diff <= limit),
            }
    (folder / "sensitivity.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    return results, metrics


def plot(native_path, geometry_path, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    with (
        np.load(native_path, allow_pickle=False) as r,
        np.load(geometry_path, allow_pickle=False) as g,
    ):
        re = r["r_edges_m"] * 1000
        ze = r["z_edges_m"] * 1000
        J = r["eddy_current_a_m2"]
        m = r["metal_mask"]
        coil = r["coil_mask"]
        fig = plt.figure(figsize=(12, 6))
        ax = fig.add_subplot(121, projection="3d")
        x = g["vertices_m"] * 1000
        tri = g["surface_triangles"]
        groups = g["groups"]
        color = np.where(groups[tri[:, 0]] == 0, "silver", "darkorange")
        ax.add_collection3d(
            Poly3DCollection(x[tri], facecolors=color, edgecolor="none", alpha=0.32)
        )
        q = r["query_m"] * 1000
        phi = np.arange(20) * 2 * np.pi / 20
        p = np.stack(
            (
                q[:, 0, None] * np.cos(phi),
                q[:, 0, None] * np.sin(phi),
                np.broadcast_to(q[:, 2, None], (len(q), len(phi))),
            ),
            axis=-1,
        )
        eddy = np.repeat(abs(J[m]), len(phi)) / 1e6
        points = ax.scatter(*p.reshape(-1, 3).T, c=eddy, cmap="inferno", s=2)
        ax.auto_scale_xyz(*x.T)
        ax.set_box_aspect(np.ptp(x, axis=0))
        fig.colorbar(points, ax=ax, shrink=0.6, label="Native |J phi| (MA/m²)")
        ax.set_title("Revolved actual coupon and source coil")
        ax = fig.add_subplot(122)
        lim = 10
        xx = (re[:-1] + re[1:]) / 2
        zz = (ze[:-1] + ze[1:]) / 2
        data = np.ma.masked_where(~m, abs(J) / 1e6)
        im = ax.pcolormesh(re, ze, data.T, cmap="inferno")
        ax.contour(xx, zz, coil.astype(float).T, levels=[0.5], colors=["darkorange"])
        ax.set_xlim(0, lim)
        ax.set_ylim(ze[np.searchsorted(ze, -5)], 5)
        ax.set_aspect("equal")
        ax.set_xlabel("r (mm)")
        ax.set_ylabel("z (mm)")
        ax.set_title("Native r-z eddy-current amplitude")
        fig.colorbar(im, ax=ax, shrink=0.7, label="MA/m²")
        fig.tight_layout()
        fig.savefig(output, dpi=160)
        plt.close(fig)
