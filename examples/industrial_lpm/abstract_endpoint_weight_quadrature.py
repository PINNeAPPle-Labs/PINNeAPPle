"""Abstract endpoint-weighted polynomial integral, no physical interpretation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import beta

from pinneapple_veriphysics.surrogate_gates import SurrogateGateResult

SEED = 16317


def exact_moments(coeff):
    """Independent beta-integral moments for polynomials on [-1,1]."""
    coeff = np.asarray(coeff, dtype=float)
    if coeff.ndim != 1 or not np.all(np.isfinite(coeff)) or len(coeff) == 0:
        raise ValueError("finite polynomial vector required")
    return float(
        sum(c * beta((k + 1) / 2, 1.5) for k, c in enumerate(coeff) if k % 2 == 0)
    )


def integrate(coeff, n):
    """Three different quadratures for dimensionless sqrt(1-x²) weight."""
    if n < 1:
        raise ValueError("positive order required")
    x, w = np.polynomial.legendre.leggauss(n)

    def f(q):
        return np.polynomial.polynomial.polyval(q, coeff)

    direct = float(np.dot(w, f(x) * np.sqrt(1 - x * x)))
    theta = (x + 1) * np.pi / 2
    mapped = float(np.dot(w, f(np.cos(theta)) * np.sin(theta) ** 2) * np.pi / 2)
    theta_c = np.arange(1, n + 1) * np.pi / (n + 1)
    weighted = float(np.dot(np.sin(theta_c) ** 2, f(np.cos(theta_c))) * np.pi / (n + 1))
    return np.array([direct, mapped, weighted])


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    if (out / "dataset.npz").exists():
        raise FileExistsError("refuse overwrite")
    rng = np.random.default_rng(SEED)
    coeff = rng.uniform(-1, 1, (20, 9))
    coeff[:, 0] += 2
    levels = np.array([4, 8, 16, 32, 64])
    truth = np.array([exact_moments(c) for c in coeff])
    estimates = np.array([[integrate(c, int(n)) for n in levels] for c in coeff])
    errors = np.abs(estimates - truth[:, None, None])
    np.savez_compressed(
        out / "dataset.npz",
        coefficients=coeff,
        levels=levels,
        truth=truth,
        estimates=estimates,
        errors=errors,
    )
    mean_error = errors.mean(0)
    checks = {
        "direct_refinement": bool(mean_error[-1, 0] < mean_error[0, 0]),
        "mapped_refinement": bool(mean_error[-1, 1] < 1e-12),
        "weighted_exactness": bool(errors[:, 1:, 2].max() < 1e-12),
        "independent_closed_form": bool(abs(exact_moments([1]) - np.pi / 2) < 1e-14),
    }
    gates = [SurrogateGateResult(k, v).to_dict() for k, v in checks.items()]
    gates.append(
        SurrogateGateResult(
            "physical_validation", None, detail="Abstract mathematical integral only"
        ).to_dict()
    )
    report = {
        "gates": gates,
        "groups": 20,
        "levels": levels.tolist(),
        "methods": [
            "direct Gauss-Legendre",
            "mapped Gauss-Legendre",
            "weighted Chebyshev-II",
        ],
        "mean_error": mean_error.tolist(),
        "max_error": errors.max(0).tolist(),
        "checks": checks,
        "decision": "REJECT" if not all(checks.values()) else "REVIEW",
        "not_run": "No physical or experimental validation; no useful learned approximation for exact known functional.",
        "sha256": hashlib.sha256((out / "dataset.npz").read_bytes()).hexdigest(),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, method in enumerate(report["methods"]):
        ax.loglog(levels, np.maximum(mean_error[:, i], 1e-16), "o-", label=method)
    ax.set(
        xlabel="Quadrature order",
        ylabel="Mean absolute integral error",
        title="Abstract weighted polynomial quadrature",
    )
    ax.legend()
    ax.grid(True, which="both", alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / "quadrature.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    run(p.parse_args().out)
