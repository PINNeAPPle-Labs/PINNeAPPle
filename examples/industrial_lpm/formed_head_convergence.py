"""Actual full meridional vessel mesh study and revolved solved-field rendering."""

import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from pinneapple_presets.cases.formed_head_reference import FormedHeadConfig, solve_formed_head


def render(r, path):
    c = r.config
    coords = r.nodes_rz_m[r.ids]
    profile = coords[:, -1]
    theta = np.linspace(0, 1.65 * np.pi, 48)
    xyz = np.stack(
        (
            profile[:, 0, None] * np.cos(theta),
            profile[:, 0, None] * np.sin(theta),
            np.broadcast_to(profile[:, 1, None], (len(profile), len(theta))),
        ),
        axis=-1,
    )
    faces = np.stack((xyz[:-1, :-1], xyz[:-1, 1:], xyz[1:, 1:], xyz[1:, :-1]), axis=-2).reshape(
        -1, 4, 3
    )
    vm = r.von_mises_pa.reshape(-1, c.through_cells)[:, -1] / 1e6
    vals = np.repeat(vm, len(theta) - 1)
    fig = plt.figure(figsize=(11, 7), constrained_layout=True)
    ax = fig.add_subplot(121, projection="3d")
    norm = plt.Normalize(0, float(max(vals)))
    coll = Poly3DCollection(
        faces,
        facecolors=plt.cm.viridis(norm(vals)),
        linewidth=0.05,
        edgecolor=(0.1, 0.1, 0.1, 0.18),
    )
    ax.add_collection3d(coll)
    rad = c.radius_m + c.thickness_m
    depth = c.shell_length_m / 2 + c.radius_m * c.head_depth_ratio + c.thickness_m
    ax.set(
        xlim=(-rad, rad),
        ylim=(-rad, rad),
        zlim=(-depth, depth),
        title="Revolved actual outer-element VM",
    )
    ax.set_box_aspect((2 * rad, 2 * rad, 2 * depth))
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="viridis"), ax=ax, label="MPa", shrink=0.6)
    bx = fig.add_subplot(122)
    meridian = r.nodes_rz_m[r.elements][:, :, [1, 0]]
    pc = PolyCollection(meridian, array=r.von_mises_pa / 1e6, cmap="viridis", edgecolors="none")
    bx.add_collection(pc)
    bx.autoscale()
    bx.set_aspect("equal")
    bx.set(title="Native full meridional Q4 field", xlabel="Axial z (m)", ylabel="Radius (m)")
    fig.suptitle(
        "Stationary civil vessel — actual axisymmetric elastic solution (not design rating)"
    )
    fig.savefig(path, dpi=170)
    plt.close(fig)


def run(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    base = FormedHeadConfig()
    rows = []
    for label, c in (
        ("coarse", replace(base, shell_cells=24, head_cells=12, through_cells=2)),
        ("medium", base),
        ("fine", replace(base, shell_cells=96, head_cells=48, through_cells=8)),
    ):
        r = solve_formed_head(c)
        d = r.diagnostics()
        rows.append({"label": label, "config": asdict(c), **d})
        np.savez_compressed(
            folder / (label + ".npz"),
            nodes_rz_m=r.nodes_rz_m,
            elements=r.elements,
            ids=r.ids,
            displacement_rz_m=r.displacement_rz_m,
            strain=r.strain,
            stress_pa=r.stress_pa,
            von_mises_pa=r.von_mises_pa,
            gauss_stress_pa=r.gauss_stress_pa,
            pressure_load_n=r.pressure_load_n,
            reactions=r.support_reaction_n,
            axial_pressure_by_face_n=r.axial_pressure_by_face_n,
        )
        print(label, d, flush=True)
        if label == "fine":
            render(r, folder / "native_3d.png")
    metrics = {"max_von_mises_pa": 0.03, "max_displacement_m": 0.02, "strain_energy_j": 0.02}
    result = {}
    for k, tol in metrics.items():
        v = [r[k] for r in rows]
        a = abs(v[1] - v[0]) / max(abs(v[1]), 1e-30)
        b = abs(v[2] - v[1]) / max(abs(v[2]), 1e-30)
        result[k] = {
            "values": v,
            "relative_coarse_mid": a,
            "relative_mid_fine": b,
            "tolerance": tol,
            "pass": bool(b <= tol and b <= a + 1e-12),
        }
    (folder / "study.json").write_text(
        json.dumps({"cases": rows, "comparisons": result}, indent=2) + "\n"
    )


if __name__ == "__main__":
    run(sys.argv[1])
