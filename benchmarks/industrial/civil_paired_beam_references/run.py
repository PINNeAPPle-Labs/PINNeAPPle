"""Separate low-load static cantilever and unloaded modal educational protocols."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

SEED = 22517
E = 2.1e9
NU = 0.3
RHO = 1000.0


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def designs():
    rng = np.random.default_rng(SEED)
    return [
        {
            "L": float(rng.uniform(0.18, 0.22)),
            "W": float(rng.uniform(0.009, 0.011)),
            "H": float(rng.uniform(0.018, 0.022)),
            "P": float(rng.uniform(0.05, 0.15)),
        }
        for _ in range(16)
    ]


def scope(p):
    if not (
        0.16 <= p["L"] <= 0.24
        and 0.008 <= p["W"] <= 0.012
        and 0.016 <= p["H"] <= 0.024
        and 0.04 <= p["P"] <= 0.2
    ):
        raise ValueError("Only bounded low-load educational specimen")


def run_native(m, step, out):
    from pinneapple_simulation.external_solvers.calculix.frd import read_frd
    from pinneapple_simulation.external_solvers.calculix.runner import run_ccx

    out.mkdir(parents=True, exist_ok=False)
    (out / "job.inp").write_text(m.deck(step))
    r = run_ccx(str(out), "job", threads=1, timeout=120, backend="native")
    (out / "ccx.log").write_text(r.stdout)
    if (
        r.returncode != 0
        or "JOB FINISHED" not in r.stdout.upper()
        or "*ERROR" in r.stdout.upper()
    ):
        raise RuntimeError("native CCX failed")
    fr = read_frd(r.frd)
    order = np.argsort(fr.node_ids)
    if not np.array_equal(fr.node_ids[order], np.arange(1, len(m.nodes) + 1)):
        raise ValueError("native node IDs mismatch")
    return r, fr, order


def static(p, out, mesh):
    from pinneapple_simulation.external_solvers.calculix.study import (
        FEModel,
        Material,
        Static,
    )
    from pinneapple_simulation.numerical_solvers.solid_fem import SolidFEM, box_mesh

    scope(p)
    L, W, H, P = (p[k] for k in ("L", "W", "H", "P"))
    g = box_mesh(L, W, H, *mesh)
    X = g.nodes
    root = g.nodes_on(x=0.0)
    tip = g.face_nodes("x+")
    fem = SolidFEM(g, E, NU)
    fem.fix(root)
    fem.load_face(tip, (0.0, 0.0, -P))
    solve = fem.solve()
    applied = fem._f.reshape(-1, 3)
    # Same consistent nodal traction as the built-in solver, not equal per-node force.
    loads = [([i], tuple(v)) for i, v in enumerate(applied) if np.any(v)]
    m = FEModel.from_hexmesh(g, "C3D8I")
    m.material = Material("illustrative", E, NU, RHO)
    _, fr, order = run_native(m, Static(fix=[(root, (1, 2, 3))], loads=loads), out)
    u, s, rf = [
        fr.field(k)[order, :w] for k, w in (("DISP", 3), ("STRESS", 6), ("FORC", 3))
    ]
    if not all(np.isfinite(v).all() for v in (u, s, rf)):
        raise ValueError("nonfinite static native result")
    rr = rf[root]
    force_error = float(np.linalg.norm(rr.sum(0) + applied.sum(0)) / P)
    moment_error = float(
        np.linalg.norm(np.cross(X[root], rr).sum(0) + np.cross(X, applied).sum(0))
        / (P * L)
    )
    Iy = W * H**3 / 12
    G = E / (2 * (1 + NU))
    d_ref = P * L**3 / (3 * E * Iy) + P * L / (5 / 6 * G * W * H)
    d_meas = float(-u[tip, 2].mean())
    fiber = g.nodes_on(x=L / 4, z=H / 2)
    if not len(fiber):
        raise ValueError("quarter-length measurement nodes absent")
    s_ref = P * (L - L / 4) * (H / 2) / Iy
    s_meas = float(abs(s[fiber, 0].mean()))
    model_diff = float(np.max(abs(u - solve.u)) / np.max(abs(u)))
    # Independent recovered stiffness energy from the built-in static stiffness matrix.
    K_e, *_ = fem._element_matrices()
    dof = (3 * g.elements[:, :, None] + np.arange(3)).reshape(len(g.elements), 24)
    ue = solve.u.ravel()[dof]
    elastic = 0.5 * float(np.einsum("mi,mij,mj->", ue, K_e, ue))
    work = 0.5 * float(np.sum(applied * solve.u))
    energy_error = abs(elastic - work) / max(abs(work), 1e-30)
    result = {
        "nodes": len(X),
        "elements": len(g.elements),
        "deflection_m": d_meas,
        "deflection_reference_m": d_ref,
        "deflection_error": abs(d_meas / d_ref - 1),
        "stress_error": abs(s_meas / s_ref - 1),
        "force_error": force_error,
        "moment_error": moment_error,
        "same_mesh_displacement_error": model_diff,
        "strain_energy_J": elastic,
        "half_work_J": work,
        "energy_error": energy_error,
    }
    write_json(out / "metrics.json", result)
    write_json(
        out / "config.json",
        {**p, "mesh": list(mesh), "E_Pa": E, "nu": NU, "protocol": "static"},
    )
    np.savez_compressed(
        out / "fields.npz",
        points_m=X,
        connectivity=g.elements,
        applied_N=applied,
        native_u_m=u,
        native_stress_Pa=s,
        native_reaction_N=rf,
        builtin_u_m=solve.u,
        builtin_stress_Pa=solve.stress,
        builtin_reaction_N=solve.reactions,
    )
    return result


def read_frequencies(dat, frd):
    text = Path(dat).read_text()
    marker = "E I G E N V A L U E   O U T P U T"
    if marker not in text:
        raise ValueError("native modal table missing")
    section = text.split(marker)[-1].split("P A R T I C I P A T I O N")[0]
    rows = re.findall(
        r"^\s*(\d+)\s+([+\-\d.Ee]+)\s+([+\-\d.Ee]+)\s+([+\-\d.Ee]+)\s+([+\-\d.Ee]+)\s*$",
        section,
        re.MULTILINE,
    )
    if [int(r[0]) for r in rows] != [1, 2, 3, 4]:
        raise ValueError("expected four mode frequencies")
    vals = np.array([float(r[3]) for r in rows])
    tags = [
        float(s.split()[2])
        for s in Path(frd).read_text().splitlines()
        if s.strip().startswith("100CL")
    ]
    if len(tags) != 4 or not np.allclose(tags, vals, rtol=1e-5, atol=0):
        raise ValueError("native FRD frequency tags disagree")
    return vals


def modal(p, out, mesh):
    from pinneapple_simulation.external_solvers.calculix.study import (
        FEModel,
        Frequency,
        Material,
    )

    scope(p)
    L, W, H = (p[k] for k in ("L", "W", "H"))
    m = FEModel.from_box(L, W, H, *mesh, "C3D8I")
    m.material = Material("illustrative", E, NU, RHO)
    X = m.nodes
    root = m.nodes_where(lambda X: X[:, 0] < 1e-9)
    run, fr, order = run_native(m, Frequency(4, fix=[(root, (1, 2, 3))]), out)
    vals = read_frequencies(run.dat, run.frd)
    modes = np.array([a["DISP"][order, :3] for a in fr.steps if "DISP" in a])
    if len(modes) != 4 or not np.isfinite(modes).all():
        raise ValueError("four finite native mode fields required")
    A = W * H
    Is = [H * W**3 / 12, W * H**3 / 12]
    beta = 1.87510406871196
    ref = np.array(
        [beta**2 / (2 * np.pi * L**2) * np.sqrt(E * inertia / (RHO * A)) for inertia in Is]
    )
    xx = np.unique(X[:, 0])
    u = beta * xx / L
    sigma = (np.cosh(beta) + np.cos(beta)) / (np.sinh(beta) + np.sin(beta))
    shape = np.cosh(u) - np.cos(u) - sigma * (np.sinh(u) - np.sin(u))
    profiles = np.array(
        [
            [mode[np.isclose(X[:, 0], v, rtol=0, atol=1e-12), 1:].mean(0) for v in xx]
            for mode in modes[:2]
        ]
    )
    fit = np.array([shape[:, None] * (shape @ q) / (shape @ shape) for q in profiles])
    shape_error = max(
        float(np.linalg.norm(q - f) / np.linalg.norm(q))
        for q, f in zip(profiles, fit, strict=True)
    )
    mode_error = float(np.max(abs(vals[:2] / ref - 1)))
    result = {
        "nodes": len(X),
        "elements": len(m.elements),
        "frequencies_Hz": vals.tolist(),
        "first_two_reference_Hz": ref.tolist(),
        "frequency_error": mode_error,
        "shape_error": shape_error,
        "base_mode_displacement": float(abs(modes[:, root]).max()),
    }
    write_json(out / "metrics.json", result)
    write_json(
        out / "config.json",
        {
            "L": L,
            "W": W,
            "H": H,
            "mesh": list(mesh),
            "E_Pa": E,
            "rho": RHO,
            "nu": NU,
            "protocol": "unloaded linear modal",
        },
    )
    np.savez_compressed(
        out / "fields.npz",
        points_m=X,
        connectivity=m.elements,
        native_modes=modes,
        frequencies_Hz=vals,
        positions_m=xx,
        first_two_profiles=profiles,
        analytical_shape=shape,
    )
    return result


def campaign(out):
    from pinneapple_veriphysics.surrogate_gates import (
        SurrogateGateReport,
        SurrogateGateResult,
    )

    out.mkdir(parents=True, exist_ok=False)
    ds = designs()
    write_json(
        out / "plan.json",
        {
            "seed": SEED,
            "cases": ds,
            "protocols": ["static", "free modal"],
            "training": "none; analytic and native cross-check",
        },
    )
    p = {"L": 0.2, "W": 0.01, "H": 0.02, "P": 0.1}
    levels = [
        {
            "static": static(p, out / f"mesh_{i}_static", m),
            "modal": modal(p, out / f"mesh_{i}_modal", m),
        }
        for i, m in enumerate(((12, 2, 4), (24, 3, 6), (48, 4, 8)))
    ]
    delta_static = abs(
        levels[-1]["static"]["deflection_m"] / levels[-2]["static"]["deflection_m"] - 1
    )
    delta_modal = float(
        np.max(
            abs(
                np.array(levels[-1]["modal"]["frequencies_Hz"][:2])
                / np.array(levels[-2]["modal"]["frequencies_Hz"][:2])
                - 1
            )
        )
    )
    write_json(
        out / "study.json",
        {
            "levels": levels,
            "static_mesh_change": delta_static,
            "modal_mesh_change": delta_modal,
        },
    )
    report = SurrogateGateReport(
        model="no trained model",
        bundle_id="civil_paired_beam_references",
        field="static and modal",
    )

    def gate(name, value, tol):
        report.results.append(
            SurrogateGateResult(name, bool(value <= tol), float(value), float(tol))
        )

    gate("static.mesh", delta_static, 0.02)
    gate("modal.mesh", delta_modal, 0.02)
    rows = []
    for i, p in enumerate(ds):
        s = static(p, out / f"case_{i:02d}_static", (24, 3, 6))
        m = modal(p, out / f"case_{i:02d}_modal", (24, 3, 6))
        rows.append({"params": p, "static": s, "modal": m})
        for name, tol in (
            ("deflection_error", 0.03),
            ("stress_error", 0.03),
            ("force_error", 1e-4),
            ("moment_error", 1e-4),
            ("same_mesh_displacement_error", 0.001),
            ("energy_error", 1e-7),
        ):
            gate(f"static.{i}.{name}", s[name], tol)
        for name, tol in (
            ("frequency_error", 0.02),
            ("shape_error", 0.03),
            ("base_mode_displacement", 1e-10),
        ):
            gate(f"modal.{i}.{name}", m[name], tol)
        print(f"native protocol pair {i + 1}/16", flush=True)
    write_json(out / "dataset.json", rows)
    report.results.append(
        SurrogateGateResult(
            "learned_surrogate",
            None,
            detail="Direct analytical/native baselines suffice",
        )
    )
    report.results.append(
        SurrogateGateResult(
            "experimental_validation", None, detail="No measured beam data"
        )
    )
    write_json(
        out / "report.json",
        {
            "status": "REJECT" if report.failed else "REVIEW",
            "gates": [r.to_dict() for r in report.results],
            "dataset_sha256": sha(out / "dataset.json"),
            "model": None,
            "training": None,
        },
    )
    render(out)


def render(out):
    import matplotlib.pyplot as plt

    a = np.load(out / "mesh_2_static" / "fields.npz")
    b = np.load(out / "mesh_2_modal" / "fields.npz")
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    X = a["points_m"]
    u = a["native_u_m"]
    ax[0].scatter(X[:, 0], u[:, 2] * 1e6, s=2, label="Native static")
    ax[0].scatter(X[:, 0], a["builtin_u_m"][:, 2] * 1e6, s=1, label="Built-in FEM")
    ax[0].set(xlabel="x (m)", ylabel="Deflection (µm)", title="Static reference")
    ax[0].legend()
    xx = b["positions_m"]
    for p in b["first_two_profiles"]:
        v = np.linalg.norm(p, axis=1)
        ax[1].plot(xx / xx[-1], v / v[-1], ".", label="Native eigenmode")
    s = b["analytical_shape"]
    ax[1].plot(xx / xx[-1], s / s[-1], "k--", label="Euler–Bernoulli")
    ax[1].set(
        xlabel="Normalized length",
        ylabel="Normalized modal amplitude",
        title="Unloaded free vibration",
    )
    ax[1].legend()
    fig.savefig(out / "paired_beams.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    campaign(parser.parse_args().out)
