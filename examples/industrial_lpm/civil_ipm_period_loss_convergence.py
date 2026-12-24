"""Native mesh and electrical-angle sensitivity for civil road EV IPM."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.civil_ipm_period_loss import (
    CivilIPMConfig,
    analytic_wire_reference,
)

from .civil_ipm_period_loss import audit_native, simulate_native


def study(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = CivilIPMConfig()
    configs = {}
    # Preserve original base and fine airgap resolutions. Compare on same
    # uniform full electrical-period sample count.
    for label, n, h in (("coarse", 288, 0.006), ("medium", 480, 0.004), ("fine", 960, 0.0025)):
        configs["mesh_" + label] = replace(c, n_gap=n, h_max_m=h, n_positions=24)
    for label, steps in (("coarse", 12), ("medium", 24), ("fine", 60)):
        configs["angle_" + label] = replace(c, n_positions=steps)
    results = {}
    for label, conf in configs.items():
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
        d = audit_native(folder / label / "native_fields.npz", {}, {}, q, y, config=conf)
        results[label] = d
        (folder / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    metrics = {}
    for category in ("mesh", "angle"):
        metrics[category] = {}
        for key, limit in (
            ("torque_mean_nm", 0.03),
            ("psi_d_wb", 0.03),
            ("psi_q_wb", 0.05),
            ("active_copper_loss_w", 0.03),
            ("stator_fundamental_iron_loss_w", 0.05),
            ("ripple_peak_to_peak_over_mean", 0.15),
        ):
            vals = [results[category + "_" + name][key] for name in ("coarse", "medium", "fine")]
            diff = abs(vals[2] - vals[1]) / max(abs(vals[2]), 1e-30)
            metrics[category][key] = {
                "values": vals,
                "relative_medium_fine": diff,
                "limit": limit,
                "pass": bool(diff <= limit),
            }
    metrics["ampere_analytic_relative_errors"] = {
        str(n): analytic_wire_reference(n) for n in (24, 32, 64)
    }
    (folder / "sensitivity.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    return results, metrics


def plot(native_path, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    with np.load(native_path, allow_pickle=False) as r:
        p = r["points_m"] * 1000
        tri = r["triangles"]
        B = np.linalg.norm(r["flux_history_t"][0], axis=1)
        fig = plt.figure(figsize=(12, 6))
        ax = fig.add_subplot(121, projection="3d")
        xx = np.column_stack((p, np.zeros(len(p))))
        # Real 2D mesh visualized as one plane of an explicitly unmodelled
        # axial extrusion; no axial field solution is implied.
        norm = plt.Normalize(0, max(float(np.percentile(B, 99.5)), 0.01))
        ax.add_collection3d(
            Poly3DCollection(xx[tri], facecolors=plt.cm.turbo(norm(B)), edgecolor="none")
        )
        ax.auto_scale_xyz(xx[:, 0], xx[:, 1], [-1.0, 1.0])
        ax.set_box_aspect((1, 1, 0.12))
        ax.set_title("Native full IPM section |B| (T)")
        fig.colorbar(
            plt.cm.ScalarMappable(norm=norm, cmap="turbo"), ax=ax, shrink=0.7, label="Tesla"
        )
        ax = fig.add_subplot(122)
        deg = np.rad2deg(r["theta_rad"]) * 4
        ax.plot(deg, r["torque_nm"], label="Native Maxwell torque")
        ax.axhline(r["torque_nm"].mean(), color="gray", linestyle="--", label="Period mean")
        ax.set_xlabel("Electrical degrees")
        ax.set_ylabel("Torque (N m)")
        ax.set_title("Actual sampled full electrical period")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output, dpi=150)
        plt.close(fig)
