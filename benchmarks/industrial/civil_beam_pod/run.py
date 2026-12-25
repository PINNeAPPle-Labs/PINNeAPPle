"""Separate low-load civil parametric POD-Galerkin teaching benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix

from pinneapple_neural.architectures.rom import latin_hypercube
from pinneapple_simulation.numerical_solvers.solid_fem import SolidFEM, box_mesh
from pinneapple_veriphysics.surrogate_gates import SurrogateGateResult

BOX = {"H": (0.12, 0.3), "W": (0.06, 0.2), "angle_deg": (0.0, 90.0)}
INNER = {k: (a + 0.1 * (b - a), b - 0.1 * (b - a)) for k, (a, b) in BOX.items()}
SEED = 22317
MESH = (30, 3, 6)
L = 2.0
LOAD = 10.0
GROUPS = {
    "train": list(range(12)),
    "dev": list(range(12, 16)),
    "locked": list(range(16, 20)),
}


def full(p, mesh=MESH):
    H, W, angle = np.asarray(p, dtype=float)
    if not all(a <= v <= b for v, (a, b) in zip(p, BOX.values(), strict=True)):
        raise ValueError("outside fixed low-load teaching parameter domain")
    m = box_mesh(L, W, H, *mesh)
    f = SolidFEM(m)
    f.fix(m.nodes_on(x=0))
    a = np.deg2rad(angle)
    f.load_face(m.face_nodes("x+"), (0.0, LOAD * np.sin(a), -LOAD * np.cos(a)))
    res = f.solve()
    ke, *_ = f._element_matrices()
    dof = (3 * m.elements[:, :, None] + np.arange(3)).reshape(len(m.elements), 24)
    k = coo_matrix(
        (
            ke.ravel(),
            (np.repeat(dof, 24, axis=1).ravel(), np.tile(dof, (1, 24)).ravel()),
        ),
        shape=(3 * len(m.nodes), 3 * len(m.nodes)),
    ).tocsr()
    fixed = np.array(sorted(f._fixed))
    free = np.setdiff1d(np.arange(3 * len(m.nodes)), fixed)
    u = res.u.ravel()
    energy = 0.5 * float(u @ k @ u)
    work = 0.5 * float(f._f @ u)
    force = float(np.linalg.norm((res.reactions + f._f.reshape(-1, 3)).sum(0)) / LOAD)
    moment = float(
        np.linalg.norm(np.cross(m.nodes, res.reactions + f._f.reshape(-1, 3)).sum(0))
        / (LOAD * L)
    )
    Iy = W * H**3 / 12
    Iz = H * W**3 / 12
    G = f.E / (2 * (1 + f.nu))
    tip_ref = np.array(
        [
            LOAD * np.sin(a) * (L**3 / (3 * f.E * Iz) + L / (5 / 6 * G * W * H)),
            -LOAD * np.cos(a) * (L**3 / (3 * f.E * Iy) + L / (5 / 6 * G * W * H)),
        ]
    )
    tip = res.u[m.face_nodes("x+")][:, 1:].mean(0)
    return {
        "coords": m.nodes,
        "elements": m.elements,
        "boundary_faces": m.boundary_faces(),
        "u": res.u,
        "stress": res.stress,
        "reaction": res.reactions,
        "applied": f._f,
        "K": k,
        "fixed": fixed,
        "free": free,
        "force": force,
        "moment": moment,
        "energy_error": abs(energy - work) / abs(work),
        "analytic_tip_error": float(
            np.linalg.norm(tip - tip_ref) / np.linalg.norm(tip_ref)
        ),
        "full_energy": energy,
    }


def galerkin(basis, r):
    """Project actual parameter-dependent condensed stiffness, no online speedup assumed."""
    k = r["K"]
    f = r["applied"]
    kb = k @ basis
    small = basis.T @ kb
    coeff = np.linalg.solve(small, basis.T @ f)
    u = basis @ coeff
    residual = k @ u - f
    return u, {
        "free_residual": float(np.linalg.norm(residual[r["free"]]) / LOAD),
        "energy_relative_error": float(
            abs(0.5 * u @ k @ u - r["full_energy"]) / abs(r["full_energy"])
        ),
        "energy_identity": float(
            abs(0.5 * u @ k @ u - 0.5 * f @ u) / max(abs(0.5 * f @ u), 1e-30)
        ),
        "fixed_error": float(abs(u[r["fixed"]]).max()),
    }


def rel(pred, y):
    return float(np.linalg.norm(pred - y) / np.linalg.norm(y))


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    if (out / "dataset.npz").exists():
        raise FileExistsError("refuse overwrite")
    train, _ = latin_hypercube(12, BOX, SEED)
    dev, _ = latin_hypercube(4, INNER, SEED + 1)
    locked, _ = latin_hypercube(4, INNER, SEED + 7)
    params = np.vstack([train, dev, locked])
    rows = [full(p) for p in params]
    y = np.stack([r["u"].ravel() for r in rows])
    np.savez_compressed(
        out / "dataset.npz",
        params=params,
        coords=np.stack([r["coords"] for r in rows]),
        elements=rows[0]["elements"],
        boundary_faces=rows[0]["boundary_faces"],
        u=np.stack([r["u"] for r in rows]),
        stress=np.stack([r["stress"] for r in rows]),
        reaction=np.stack([r["reaction"] for r in rows]),
        applied=np.stack([r["applied"] for r in rows]),
        fixed=rows[0]["fixed"],
        metrics=np.array(
            [
                [
                    r[k]
                    for k in ("force", "moment", "energy_error", "analytic_tip_error")
                ]
                for r in rows
            ]
        ),
    )
    native = {
        k: float(max(r[k] for r in rows))
        for k in ("force", "moment", "energy_error", "analytic_tip_error")
    }
    if max(native[k] for k in ("force", "moment", "energy_error")) > 1e-8:
        raise ValueError("native balance failed")
    _, singular, vt = np.linalg.svd(y[:12], full_matrices=False)
    candidates = []
    for rank in (1, 2, 4, 6, 8, 12):
        errors = [rel(galerkin(vt[:rank].T, rows[i])[0], y[i]) for i in GROUPS["dev"]]
        candidates.append(
            {
                "rank": rank,
                "max_dev_error": max(errors),
                "median_dev_error": float(np.median(errors)),
            }
        )
    viable = [r for r in candidates if r["max_dev_error"] < 0.01]
    rank = (
        min(viable, key=lambda r: r["rank"])
        if viable
        else min(candidates, key=lambda r: r["max_dev_error"])
    )["rank"]
    basis = vt[:rank].T
    pred = []
    gates_data = []
    for r in rows:
        u, m = galerkin(basis, r)
        pred.append(u)
        gates_data.append(m)
    pred = np.stack(pred)
    std = np.maximum(train.std(0), 1e-12)
    near = [
        int(np.argmin(np.linalg.norm((train - p) / std, axis=1))) for p in params[16:]
    ]
    base = y[near]
    locked_rel = [rel(p, t) for p, t in zip(pred[16:], y[16:], strict=True)]
    baseline = [rel(p, t) for p, t in zip(base, y[16:], strict=True)]
    radius = float(np.quantile(abs(pred[12:16] - y[12:16]), 0.9))
    coverage = float(np.mean(abs(pred[16:] - y[16:]) <= radius))
    limits = {k: float(max(r[k] for r in gates_data[16:])) for k in gates_data[0]}
    gates = [
        SurrogateGateResult(
            "native_balance",
            True,
            max(native[k] for k in ("force", "moment", "energy_error")),
            1e-8,
        ).to_dict(),
        SurrogateGateResult(
            "native_analytic",
            native["analytic_tip_error"] < 0.05,
            native["analytic_tip_error"],
            0.05,
        ).to_dict(),
        SurrogateGateResult(
            "locked_beats_nearest",
            float(np.median(locked_rel)) < float(np.median(baseline)),
        ).to_dict(),
        SurrogateGateResult(
            "locked_field", max(locked_rel) < 0.03, max(locked_rel), 0.03
        ).to_dict(),
        SurrogateGateResult(
            "locked_free_residual",
            limits["free_residual"] < 0.01,
            limits["free_residual"],
            0.01,
        ).to_dict(),
        SurrogateGateResult(
            "locked_energy",
            limits["energy_relative_error"] < 0.01,
            limits["energy_relative_error"],
            0.01,
        ).to_dict(),
        SurrogateGateResult(
            "locked_fixed", limits["fixed_error"] < 1e-12, limits["fixed_error"], 1e-12
        ).to_dict(),
        SurrogateGateResult(
            "dev_interval_coverage", coverage >= 0.85, coverage, 0.85
        ).to_dict(),
        SurrogateGateResult(
            "experimental_validation",
            None,
            detail="Academic low-load numerical FEM only",
        ).to_dict(),
    ]
    np.savez_compressed(
        out / "rom.npz",
        basis=basis,
        singular_values=singular,
        rank=rank,
        train_parameters=train,
        train_scale=std,
    )
    np.savez_compressed(
        out / "predictions.npz",
        locked=pred[16:],
        native=y[16:],
        nearest=base,
        dev_radius=radius,
    )
    report = {
        "groups": GROUPS,
        "rank": rank,
        "rank_selection_dev": candidates,
        "native": native,
        "locked_relative": locked_rel,
        "nearest_relative": baseline,
        "locked_metrics": limits,
        "coverage": coverage,
        "dev_radius": radius,
        "gates": gates,
        "decision": "REJECT" if any(g["passed"] is False for g in gates) else "REVIEW",
        "hashes": {
            k: hashlib.sha256((out / k).read_bytes()).hexdigest()
            for k in ("dataset.npz", "rom.npz")
        },
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].semilogy(np.arange(1, len(singular) + 1), singular / singular[0], "o-")
    axes[0].axvline(rank, color="gray", ls="--")
    axes[0].set(
        xlabel="POD mode",
        ylabel="Normalized singular value",
        title="Train-only basis spectrum",
    )
    xx = np.arange(4)
    axes[1].bar(xx - 0.15, locked_rel, 0.3, label="POD-Galerkin")
    axes[1].bar(xx + 0.15, baseline, 0.3, label="nearest train")
    axes[1].set(xlabel="Locked geometry group", ylabel="Relative displacement L2")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out / "rom.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    run(p.parse_args().out)
