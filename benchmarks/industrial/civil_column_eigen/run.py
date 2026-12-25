"""Low-scale educational linear eigenvalue reference; not a structural rating tool."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

SEED = 21217
E = 2.1e9
NU = 0.3


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def designs():
    # Fixed, bounded academic similarity specimens; no optimization or operating design.
    rng = np.random.default_rng(SEED)
    return [
        {
            "L_m": float(rng.uniform(0.17, 0.23)),
            "a_m": float(rng.uniform(0.0035, 0.0045)),
        }
        for _ in range(16)
    ]


def euler(L, a):
    return np.pi**2 * E * a**4 / (48 * L**2)


def read_eigen_values(dat_path, frd_path):
    text = Path(dat_path).read_text()
    marker = "B U C K L I N G   F A C T O R   O U T P U T"
    if marker not in text:
        raise ValueError("native eigenvalue table missing")
    rows = re.findall(
        r"^\s*(\d+)\s+([+\-\d.Ee]+)\s*$", text.split(marker)[-1], re.MULTILINE
    )
    if [int(i) for i, _ in rows] != [1, 2]:
        raise ValueError("expected two native eigenvalues")
    values = np.array([float(v) for _, v in rows])
    headers = [
        float(s.split()[2])
        for s in Path(frd_path).read_text().splitlines()
        if s.strip().startswith("100CL")
    ]
    # CCX writes an initial zero reference-state displacement followed by the two eigenmodes.
    # Verify table against actual FRD eigenvalue tags; never treat zero state as a mode.
    if (
        len(headers) != 3
        or headers[0] != 0
        or not np.allclose(headers[1:], values, rtol=1e-5, atol=0)
    ):
        raise ValueError("FRD eigen tags disagree with native .dat table")
    return values


def native(p, out, mesh):
    from pinneapple_simulation.external_solvers.calculix.frd import read_frd
    from pinneapple_simulation.external_solvers.calculix.runner import run_ccx
    from pinneapple_simulation.external_solvers.calculix.study import (
        Buckle,
        FEModel,
        Material,
    )

    L, a = p["L_m"], p["a_m"]
    if not (0.16 <= L <= 0.24 and 0.003 <= a <= 0.005):
        raise ValueError("Only bounded low-scale educational specimens")
    out.mkdir(parents=True, exist_ok=False)
    nx, ny, nz = mesh
    m = FEModel.from_box(L, a, a, nx, ny, nz, "C3D8I")
    m.material = Material("illustrative", E, NU, 1000.0)
    base = m.nodes_where(lambda X: X[:, 0] < 1e-9)
    tip = m.nodes_where(lambda X: X[:, 0] > L - 1e-9)
    step = Buckle(2, fix=[(base, (1, 2, 3))], loads=[(tip, (-1.0, 0, 0))])
    (out / "job.inp").write_text(m.deck(step))
    write_json(
        out / "config.json",
        {
            **p,
            "mesh": list(mesh),
            "E_Pa": E,
            "nu": NU,
            "reference_vector_N": -1.0,
            "scope": "mathematical eigenvalue teaching specimen",
        },
    )
    run = run_ccx(str(out), "job", threads=1, timeout=120, backend="native")
    (out / "ccx.log").write_text(run.stdout)
    if (
        run.returncode != 0
        or "JOB FINISHED" not in run.stdout.upper()
        or "*ERROR" in run.stdout.upper()
    ):
        raise RuntimeError("native eigen solve failed")
    vals = read_eigen_values(run.dat, run.frd)
    fr = read_frd(run.frd)
    order = np.argsort(fr.node_ids)
    if not np.array_equal(fr.node_ids[order], np.arange(1, len(m.nodes) + 1)):
        raise ValueError("native node IDs mismatch")
    fields = [s["DISP"][order, :3] for s in fr.steps if "DISP" in s]
    if len(fields) != 3 or not np.isfinite(fields).all():
        raise ValueError("missing native reference-state/eigenmode fields")
    modes = np.asarray(fields[1:])
    locations = np.unique(m.nodes[:, 0])
    profiles = np.asarray(
        [
            [
                mode[np.isclose(m.nodes[:, 0], x, atol=1e-12, rtol=0), 1:].mean(0)
                for x in locations
            ]
            for mode in modes
        ]
    )
    analytical = 1 - np.cos(np.pi * locations / (2 * L))
    fitted = np.asarray(
        [
            analytical[:, None] * (analytical @ profile) / (analytical @ analytical)
            for profile in profiles
        ]
    )
    shape_error = max(
        float(np.linalg.norm(q - f) / np.linalg.norm(q))
        for q, f in zip(profiles, fitted, strict=True)
    )
    orthogonality = abs(
        float(
            np.vdot(profiles[0], profiles[1])
            / (np.linalg.norm(profiles[0]) * np.linalg.norm(profiles[1]))
        )
    )
    ref = float(euler(L, a))
    result = {
        "nodes": len(m.nodes),
        "elements": len(m.elements),
        "mode_factors": vals.tolist(),
        "euler_reference": ref,
        "eigenvalue_relative_error": float(np.max(abs(vals / ref - 1))),
        "pair_split_relative": float(abs(vals[0] - vals[1]) / np.mean(vals)),
        "shape_error": shape_error,
        "mode_orthogonality": orthogonality,
        "base_mode_displacement": float(abs(modes[:, base]).max()),
    }
    write_json(out / "metrics.json", result)
    np.savez_compressed(
        out / "fields.npz",
        points_m=m.nodes,
        connectivity=m.elements,
        modes=modes,
        reference_state=fields[0],
        axial_position_m=locations,
        lateral_profiles=profiles,
        shape_analytic=analytical,
        eigenvalues=vals,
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
            "protocol": "independent verification only; no model selection",
        },
    )
    nominal = {"L_m": 0.2, "a_m": 0.004}
    levels = [
        native(nominal, out / f"mesh_{i}", m)
        for i, m in enumerate(((20, 2, 2), (40, 3, 3), (60, 4, 4)))
    ]
    delta = abs(levels[-1]["mode_factors"][0] / levels[-2]["mode_factors"][0] - 1)
    write_json(
        out / "study.json",
        {"levels": levels, "relative_change": delta, "threshold": 0.02},
    )
    report = SurrogateGateReport(
        model="no learned model",
        bundle_id="civil_educational_column",
        field="eigenvalues and modes",
    )

    def gate(name, value, tol):
        report.results.append(
            SurrogateGateResult(name, bool(value <= tol), float(value), float(tol))
        )

    gate("mesh_eigenvalue_sensitivity", delta, 0.02)
    for i, r in enumerate(levels):
        gate(f"mesh.{i}.euler", r["eigenvalue_relative_error"], 0.02)
        gate(f"mesh.{i}.shape", r["shape_error"], 0.03)
    rows = []
    for i, p in enumerate(ds):
        r = native(p, out / f"case_{i:02d}", (40, 3, 3))
        rows.append({**p, **r})
        for name, tol in (
            ("eigenvalue_relative_error", 0.02),
            ("pair_split_relative", 0.01),
            ("shape_error", 0.03),
            ("mode_orthogonality", 0.03),
            ("base_mode_displacement", 1e-10),
        ):
            gate(f"native.{i}.{name}", r[name], tol)
        print(f"native {i + 1}/16", flush=True)
    write_json(out / "dataset.json", rows)
    report.results.append(
        SurrogateGateResult(
            "learned_surrogate",
            None,
            detail="Analytical Euler reference is available; no meaningful fitted model claimed",
        )
    )
    report.results.append(
        SurrogateGateResult(
            "experimental_validation", None, detail="No experimental specimen data"
        )
    )
    write_json(
        out / "report.json",
        {
            "status": "REJECT" if report.failed else "REVIEW",
            "gates": [r.to_dict() for r in report.results],
            "dataset_sha256": sha(out / "dataset.json"),
            "model": None,
            "iterations": None,
            "reason": "Independent native verification; no training",
        },
    )
    render(out)


def render(out):
    import matplotlib.pyplot as plt

    d = np.load(out / "mesh_2" / "fields.npz")
    x = d["axial_position_m"]
    fig, ax = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    for p in d["lateral_profiles"]:
        norm = np.linalg.norm(p, axis=1)
        ax[0].plot(x / x[-1], norm / norm[-1], ".", label="Native eigenmode")
    ax[0].plot(x / x[-1], d["shape_analytic"], "k--", label="Euler reference")
    ax[0].set(
        xlabel="Normalized length",
        ylabel="Normalized lateral mode",
        title="Eigenmode shape",
    )
    ax[0].legend()
    rows = json.loads((out / "dataset.json").read_text())
    refs = [i["euler_reference"] for i in rows]
    vals = [i["mode_factors"][0] for i in rows]
    ax[1].scatter(refs, vals, label="Native")
    ax[1].plot(
        [min(refs), max(refs)],
        [min(refs), max(refs)],
        "k--",
        label="Analytical equality",
    )
    ax[1].set(
        xlabel="Reference eigenvalue",
        ylabel="Native eigenvalue",
        title="Independent mathematical check",
    )
    ax[1].legend()
    fig.savefig(out / "eigen.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    campaign(args.out)
