"""Actual numerical verification of the new abstract Duffing dataset loader."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from pinneapple_data.datasets import load_dataset
from pinneapple_veriphysics.verify import Check, Report


def reference(t, alpha, beta, x0, v0):
    sol = solve_ivp(
        lambda _, s: (s[1], -alpha * s[0] - beta * s[0] ** 3),
        (0, float(t[-1])),
        (x0, v0),
        t_eval=t,
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
    )
    if not sol.success or len(sol.t) != len(t):
        raise RuntimeError(sol.message)
    return sol.y.T


def energy(s, alpha, beta):
    x, v = s.T
    return v * v / 2 + alpha * x * x / 2 + beta * x**4 / 4


def relative(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-15))


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    checks = []
    # Fixed sixteen dimensionless initial-condition/coefficient combinations.
    for i in range(16):
        alpha = 0.7 + 0.1 * (i % 4)
        beta = 0.15 + 0.2 * (i // 4)
        x0 = 0.35 + 0.13 * (i % 4)
        v0 = -0.3 + 0.2 * (i // 4)
        params = {"alpha": alpha, "beta": beta, "x0": x0, "v0": v0}
        errors = []
        drifts = []
        record = {}
        for dt in (0.02, 0.01, 0.005):
            data = load_dataset("duffing_oscillator", T=20.0, dt=dt, **params)
            t, s = data["t"], data["X"]
            ref = reference(t, **params)
            err = relative(s, ref)
            e = energy(s, alpha, beta)
            drift = float(np.max(abs(e - e[0])) / e[0])
            errors.append(err)
            drifts.append(drift)
            tag = str(dt).replace(".", "p")
            record["t_" + tag] = t
            record["state_" + tag] = s
            record["reference_" + tag] = ref
            record["energy_" + tag] = e
        order = float(np.log2(errors[-2] / errors[-1]))
        rows.append(
            {
                "id": i,
                "params": params,
                "errors": errors,
                "energy_drifts": drifts,
                "fine_order": order,
            }
        )
        np.savez_compressed(out / f"case_{i:02d}.npz", **params, **record)
        for key, value, limit in (
            ("fine_error", errors[-1], 1e-7),
            ("fine_energy_drift", drifts[-1], 1e-7),
            ("inverse_order", 1 / order, 1 / 3.6),
        ):
            checks.append(
                Check(f"{i}.{key}", "passed" if value <= limit else "failed", value, limit)
            )
    # Independent exact harmonic limit, beta=0.
    d = load_dataset("duffing_oscillator", alpha=1.3, beta=0.0, x0=0.6, v0=0.2)
    t = d["t"]
    omega = np.sqrt(1.3)
    harmonic = np.column_stack(
        (
            0.6 * np.cos(omega * t) + 0.2 / omega * np.sin(omega * t),
            -0.6 * omega * np.sin(omega * t) + 0.2 * np.cos(omega * t),
        )
    )
    harmonic_error = relative(d["X"], harmonic)
    checks.append(
        Check(
            "harmonic_limit", "passed" if harmonic_error <= 1e-7 else "failed", harmonic_error, 1e-7
        )
    )
    np.savez_compressed(out / "harmonic.npz", t=t, state=d["X"], exact=harmonic)
    default = load_dataset("duffing_oscillator")
    np.savez_compressed(
        out / "default.npz", t=default["t"], x=default["x"], v=default["v"], X=default["X"]
    )
    checks.append(
        Check(
            "default_count",
            "passed" if len(default["t"]) == 2000 else "failed",
            len(default["t"]),
            2000,
        )
    )
    checks.append(
        Check(
            "model", "not run", detail="No model fit, no old dataset or legacy label to replicate."
        )
    )
    checks.append(
        Check("experiment", "not run", detail="Dimensionless mathematical synthetic data only.")
    )
    report = {
        "cases": rows,
        "harmonic_error": harmonic_error,
        "default_count": len(default["t"]),
        "status": "REJECT" if any(c.status == "failed" for c in checks) else "REVIEW",
        "verification": Report("evaluation", checks).to_dict(),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5), constrained_layout=True)
    ax[0].plot(default["t"], default["x"], label="x")
    ax[0].plot(default["t"], default["v"], label="v")
    ax[0].set(xlabel="time (dimensionless)", ylabel="state (dimensionless)")
    ax[0].legend()
    ax[1].plot(default["x"], default["v"])
    ax[1].set(xlabel="x (dimensionless)", ylabel="v (dimensionless)", title="Default phase curve")
    fig.savefig(out / "fields.png", dpi=150)
    print(
        json.dumps(
            {
                "status": report["status"],
                "harmonic_error": harmonic_error,
                "max_errors": np.max([r["errors"] for r in rows], axis=0).tolist(),
                "max_drifts": np.max([r["energy_drifts"] for r in rows], axis=0).tolist(),
                "min_order": min(r["fine_order"] for r in rows),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out)
