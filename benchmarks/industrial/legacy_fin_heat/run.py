"""Actual original civil steady passive-fin thermal case and mesh evidence."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from pinneapple_simulation.external_solvers.calculix.frd import read_frd
from pinneapple_simulation.external_solvers.calculix.runner import run_ccx
from pinneapple_simulation.external_solvers.calculix.study import (
    FEModel,
    Heat,
    Material,
)

L, W, T, K, H, TB, TI = 0.1, 0.02, 0.004, 200.0, 50.0, 100.0, 20.0
TIERS = ((25, 2, 1), (50, 4, 2), (100, 8, 4))
SIGNS = np.array(
    [
        [-1, -1, -1],
        [1, -1, -1],
        [1, 1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
        [1, -1, 1],
        [1, 1, 1],
        [-1, 1, 1],
    ]
)


def analytic(x):
    m = np.sqrt(H * 2 * (W + T) / (K * W * T))
    hk = H / (m * K)
    return TI + (TB - TI) * (np.cosh(m * (L - x)) + hk * np.sinh(m * (L - x))) / (
        np.cosh(m * L) + hk * np.sinh(m * L)
    )


def thermal_ledger(nodes, elements, film_faces, temperature, base, shape):
    """Independent trilinear weak residual from actual native temperature field."""
    widths = np.array([L, W, T]) / np.array(shape)
    ke = np.zeros((8, 8))
    for q in itertools.product((-1 / np.sqrt(3), 1 / np.sqrt(3)), repeat=3):
        deriv = np.empty((8, 3))
        for j in range(3):
            other = [i for i in range(3) if i != j]
            deriv[:, j] = (
                SIGNS[:, j]
                * np.prod((1 + SIGNS[:, other] * np.asarray(q)[other]), axis=1)
                / 8
            )
        grad = deriv * 2 / widths
        ke += K * grad @ grad.T * np.prod(widths) / 8
    residual = np.zeros(len(nodes))
    # Native FRD temperature output uses six significant digits. Known prescribed
    # values are exact; free-node uncertainty is half the final decimal digit.
    uncertainty = 0.5 * 10.0 ** (
        np.floor(np.log10(np.maximum(abs(temperature), 1e-30))) - 5
    )
    uncertainty[base] = 0
    rounding_bound = np.zeros(len(nodes))
    np.add.at(
        rounding_bound, elements.ravel(), (uncertainty[elements] @ abs(ke).T).ravel()
    )
    np.add.at(residual, elements.ravel(), (temperature[elements] @ ke.T).ravel())
    mass = np.array([[4, 2, 1, 2], [2, 4, 2, 1], [1, 2, 4, 2], [2, 1, 2, 4]]) / 36
    area = np.linalg.norm(
        np.cross(
            nodes[film_faces[:, 1]] - nodes[film_faces[:, 0]],
            nodes[film_faces[:, 3]] - nodes[film_faces[:, 0]],
        ),
        axis=1,
    )
    conv = H * area[:, None] * ((temperature[film_faces] - TI) @ mass.T)
    np.add.at(residual, film_faces.ravel(), conv.ravel())
    np.add.at(
        rounding_bound,
        film_faces.ravel(),
        (H * area[:, None] * (uncertainty[film_faces] @ mass.T)).ravel(),
    )
    qout = float(conv.sum())
    qbase = float(residual[base].sum())
    free = np.ones(len(nodes), bool)
    free[base] = False
    return {
        "base_assembly_W": qbase,
        "film_integral_W": qout,
        "energy_relative_error": abs(qbase - qout) / qout,
        "free_residual_l1_W": float(abs(residual[free]).sum()),
        "free_residual_l1_relative": float(abs(residual[free]).sum() / qout),
        "free_residual_max_W": float(abs(residual[free]).max()),
        "free_residual_rounding_bound_max_W": float(rounding_bound[free].max()),
        "free_residual_excess_over_rounding_bound_W": float(
            np.maximum(abs(residual[free]) - rounding_bound[free], 0).max()
        ),
    }


def native(out, tier):
    out.mkdir(parents=True, exist_ok=False)
    shape = TIERS[tier]
    m = FEModel.from_box(L, W, T, *shape, "C3D8")
    m.material = Material("aluminium", 70e9, 0.33, 2700.0, conductivity=K)
    base = m.nodes_where(lambda X: X[:, 0] < 1e-9)
    skin = m.faces_where(lambda C: C[:, 0] > 1e-9)
    step = Heat(temperature=[(base, TB)], film=[(skin, (TI, H))], initial=TI)
    (out / "job.inp").write_text(m.deck(step))
    (out / "settings.json").write_text(
        json.dumps(
            {
                "shape": shape,
                "dimensions_m": [L, W, T],
                "conductivity_W_mK": K,
                "film_W_m2K": H,
                "base_C": TB,
                "ambient_C": TI,
                "original": tier == 1,
            },
            indent=2,
        )
    )
    run = run_ccx(str(out), "job", threads=1, timeout=180, backend="native")
    (out / "ccx.log").write_text(run.stdout)
    if (
        run.returncode != 0
        or "JOB FINISHED" not in run.stdout.upper()
        or "*ERROR" in run.stdout.upper()
    ):
        raise RuntimeError("native CCX failed")
    fr = read_frd(run.frd)
    order = np.argsort(fr.node_ids)
    if not np.array_equal(fr.node_ids[order], np.arange(1, len(m.nodes) + 1)):
        raise ValueError("native node alignment")
    temp = [s["NDTEMP"][order, 0] for s in fr.steps if "NDTEMP" in s][-1]
    flux = [s["FLUX"][order, :3] for s in fr.steps if "FLUX" in s]
    if not flux:
        # Preserve native HFL block under its emitted field name, never invent.
        flux = [s["HFL"][order, :3] for s in fr.steps if "HFL" in s]
    if not np.isfinite(temp).all():
        raise ValueError("nonfinite temperature")
    e, f, c = m.boundary_faces()
    faces = np.asarray(c)
    selected = np.array([m.nodes[row, 0].mean() > 1e-9 for row in faces])
    film_faces = faces[selected]
    if not np.array_equal(e[selected], skin[0]) or not np.array_equal(
        f[selected], skin[1]
    ):
        raise ValueError("film face mapping mismatch")
    truth = analytic(m.nodes[:, 0])
    tip = m.nodes[:, 0] > L - 1e-9
    result = {
        "tier": tier,
        "original": tier == 1,
        "nodes": len(m.nodes),
        "elements": len(m.elements),
        "native_flux_available": bool(flux),
        "temperature_min_C": float(temp.min()),
        "temperature_max_C": float(temp.max()),
        "base_error_C": float(abs(temp[base] - TB).max()),
        "tip_C": float(temp[tip].mean()),
        "analytic_tip_C": float(truth[tip].mean()),
        "analytic_relative_l2": float(
            np.linalg.norm(temp - truth) / np.linalg.norm(truth - TI)
        ),
        **thermal_ledger(m.nodes, m.elements, film_faces, temp, base, shape),
    }
    data = {
        "coords": m.nodes,
        "elements": m.elements,
        "boundary_faces": faces,
        "film_faces": film_faces,
        "temperature": temp,
        "analytic_temperature": truth,
        "base_nodes": base,
    }
    if flux:
        data["native_flux"] = flux[-1]
    np.savez_compressed(out / "fields.npz", **data)
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    return result


def summarize(out):
    import hashlib

    import matplotlib

    from pinneapple_veriphysics.surrogate_gates import SurrogateGateResult

    rows = [
        json.loads((out / f"tier{i}" / "metrics.json").read_text()) for i in range(3)
    ]
    gates = []
    for i, r in enumerate(rows):
        for name, value, tol in (
            ("base", r["base_error_C"], 1e-10),
            ("analytic", r["analytic_relative_l2"], 0.01),
            ("energy", r["energy_relative_error"], 1e-4),
            (
                "rounding_envelope",
                r["free_residual_excess_over_rounding_bound_W"],
                1e-10,
            ),
        ):
            gates.append(
                SurrogateGateResult(
                    f"tier{i}_{name}", value < tol, value, tol
                ).to_dict()
            )
        gates.append(
            SurrogateGateResult(
                f"tier{i}_bounds",
                TI <= r["temperature_min_C"] <= r["temperature_max_C"] <= TB,
            ).to_dict()
        )
    gates.append(
        SurrogateGateResult(
            "experimental_validation",
            None,
            detail="3D numerical steady fin, no experiment",
        ).to_dict()
    )
    files = [p for p in sorted(out.glob("tier*/**/*")) if p.is_file()]
    report = {
        "tiers": rows,
        "gates": gates,
        "decision": "REJECT" if any(g["passed"] is False for g in gates) else "REVIEW",
        "file_sha256": {
            str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files
        },
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    with np.load(out / "tier2" / "fields.npz") as d:
        X = d["coords"] * 1000
        F = d["boundary_faces"]
        tris = np.vstack([F[:, [0, 1, 2]], F[:, [0, 2, 3]]])
        temp = d["temperature"]
    fig = plt.figure(figsize=(11, 4))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    mesh = Poly3DCollection(X[tris], linewidths=0, cmap="inferno")
    mesh.set_array(temp[tris].mean(1))
    ax.add_collection3d(mesh)
    ax.auto_scale_xyz(X[:, 0], X[:, 1], X[:, 2])
    ax.set_box_aspect(np.ptp(X, axis=0))
    ax.set(
        xlabel="x (mm)",
        ylabel="y (mm)",
        zlabel="z (mm)",
        title="Native fine fin temperature",
    )
    fig.colorbar(mesh, ax=ax, shrink=0.6, label="°C")
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.scatter(X[:, 0], temp, s=1, alpha=0.2, label="native")
    x = np.linspace(0, L, 100)
    ax2.plot(x * 1000, analytic(x), color="black", label="analytic convective tip")
    ax2.set(
        xlabel="x (mm)",
        ylabel="Temperature (°C)",
        title="Independent analytic comparison",
    )
    ax2.legend()
    fig.tight_layout()
    fig.savefig(out / "fin.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--tier", type=int, choices=(0, 1, 2))
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    if a.summary:
        summarize(a.out)
    elif a.tier is None:
        p.error("provide --tier or --summary")
    else:
        print(json.dumps(native(a.out, a.tier), indent=2))
