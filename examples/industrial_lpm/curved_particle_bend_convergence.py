"""Reproducible spatial/temporal/parcel sensitivity and true toroidal wall plot."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.curved_particle_bend import (
    CurvedBendConfig,
    carrier,
)

from .curved_particle_bend import audit_native, simulate_native


def straight_limit(c):
    c = replace(c, radius_ratio=1000.0)
    points, mesh, boundary, u, G, _ = carrier(c)
    radius = c.diameter_m / 2
    expected = 2 * c.mean_velocity_m_s * (1 - (points**2).sum(axis=1) / radius**2)
    exact_gradient = 32 * c.liquid_viscosity_pa_s * c.mean_velocity_m_s / c.diameter_m**2
    return {
        "velocity_relative_l2": float(np.linalg.norm(u - expected) / np.linalg.norm(expected)),
        "gradient_relative": float(abs(G / (c.radius_ratio * c.diameter_m) / exact_gradient - 1)),
    }


def study(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = CurvedBendConfig()
    cases = {}
    for label, n, m in (("coarse", 5, 20), ("medium", 10, 40), ("fine", 20, 80)):
        cases["space_" + label] = replace(c, radial_cells=n, theta_cells=m, arc_cells=24)
    for label, dt in (("coarse", 0.05), ("medium", 0.025), ("fine", 0.0125)):
        cases["time_" + label] = replace(c, time_step_s=dt)
    for label, n in (("coarse", 512), ("medium", 1024), ("fine", 2048)):
        cases["parcels_" + label] = replace(c, particle_count=n)
    results = {}
    for label, conf in cases.items():
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
        results[label] = audit_native(
            folder / label / "native_fields.npz", {}, {}, q, y, config=conf
        )
        if label.startswith("space"):
            results[label]["straight_limit"] = straight_limit(conf)
        (folder / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    # Peak cell flux depends on wall bin size, intentionally excluded from
    # space convergence; particle-map resolution changes across mesh levels.
    metrics = ("pressure_drop_pa", "deposition_fraction", "impact_power_w")
    sensitivity = {}
    for kind in ("space", "time", "parcels"):
        sensitivity[kind] = {}
        for key in metrics:
            vals = [results[kind + "_" + level][key] for level in ("coarse", "medium", "fine")]
            diff = abs(vals[2] - vals[1]) / max(abs(vals[2]), 1e-30)
            limit = 0.03 if key == "pressure_drop_pa" else 0.1
            sensitivity[kind][key] = {
                "values": vals,
                "relative_medium_fine": diff,
                "limit": limit,
                "pass": bool(diff <= limit),
            }
    (folder / "sensitivity.json").write_text(
        json.dumps(sensitivity, indent=2, allow_nan=False) + "\n"
    )
    return results, sensitivity


def plot(native_path, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    with np.load(native_path, allow_pickle=False) as r:
        v = r["vertices_m"]
        tri = r["surface_triangles"]
        dep = r["contact_mass_flux_kg_m2_s"]
        pos = r["parcel_position_m"]
        states = r["parcel_state"]
        fig = plt.figure(figsize=(11, 5))
        ax = fig.add_subplot(121, projection="3d")
        values = np.tile(dep, 2)
        norm = plt.Normalize(0, max(float(values.max()), 1e-20))
        surf = Poly3DCollection(
            v[tri], facecolors=plt.cm.viridis(norm(values)), edgecolor="none", alpha=0.9
        )
        ax.add_collection3d(surf)
        ax.auto_scale_xyz(*v.T)
        ax.set_box_aspect(np.ptp(v, axis=0))
        fig.colorbar(
            plt.cm.ScalarMappable(norm=norm, cmap="viridis"),
            ax=ax,
            shrink=0.65,
            label="First-contact flux (kg/m²/s)",
        )
        ax.set_title("Native toroidal surface (not wear life)")
        ax = fig.add_subplot(122, projection="3d")
        ax.add_collection3d(
            Poly3DCollection(v[tri], facecolor="lightgrey", edgecolor="none", alpha=0.12)
        )
        hit = pos[states == 1]
        ex = pos[states == 2]
        ax.scatter(*hit.T, s=4, label="First contact")
        ax.scatter(*ex.T, s=2, label="Outlet")
        ax.auto_scale_xyz(*v.T)
        ax.set_box_aspect(np.ptp(v, axis=0))
        ax.legend()
        ax.set_title("Native particle endpoints")
        for a in fig.axes[:2]:
            a.set_xlabel("x (m)")
        fig.tight_layout()
        fig.savefig(output, dpi=150)
        plt.close(fig)
