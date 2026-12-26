"""The leaderboard: N models on one case, seven numbers each, baselines included.

Why this exists
---------------
``benchmarks/lpm_compare.py`` compares the LPM against the constant field and the nearest shape, one model per run.
The question a surrogate campaign actually asks -- *which* encoder, width, depth or architecture, and by how much -- had
no command: it meant running the harness N times and joining tables by hand, which is how a comparison stops being one.
And two of the seven numbers a campaign needs were missing from every LPM path: peak memory and per-batch latency. The
measurers existed, in ``pinneapple_arena.fieldbench.metrics``, and nothing in the LPM called them.

What a row carries, and why each column is not decoration
---------------------------------------------------------
=====================  ===============================================================================
``relative_l2``        the error that matters, on the held-out split
``generalization_gap`` train minus test: a model that memorises looks great on the first and only on the first
``peak_memory_mb``     the number that decides whether the case fits on this machine at all
``train_seconds``      what the model costs to make, not only to run
``latency_ms``         per batch, not per point: what a deployment pays for one call
``speedup``            against the solver's own cost for one case -- ``inf`` is honest, ``1.0`` is not a result
``physics_residual``   the PDE residual of the *prediction*, which accuracy alone does not see
=====================  ===============================================================================

The three baselines are not optional. A model that beats the constant field has learned something about the *data*; a
model that beats a POD of the training fields has learned something about the *parameter*; a model that beats the
nearest shape has learned something about the *geometry*. Without the three, "it beats the baseline" says nothing.

Example
-------
    python -m benchmarks.lpm_leaderboard --case channel --out /tmp/board
"""
from __future__ import annotations

import json
import math
import time
import tracemalloc
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["Row", "Case", "Candidate", "ConstantModel", "PODModel", "KNNModel", "RidgeModel", "ExactChannelModel",
           "measure", "leaderboard", "channel_case", "main"]


# ── the case ────────────────────────────────────────────────────────────────────────────────────────────────
@dataclass
class Case:
    """A field problem in matrix form: designs in, fields out, split into train and test rows."""

    name: str
    x_train: np.ndarray                 # (n_train, d) design parameters, already scaled? no: raw, and the model scales
    y_train: np.ndarray                 # (n_train, m) field values at fixed sampling points
    x_test: np.ndarray
    y_test: np.ndarray
    tolerance: float = 0.05
    solver_seconds: float | None = None  # one reference simulation, for the speedup column
    residual: Callable[[np.ndarray, np.ndarray], float] | None = None
    note: str = ""


def channel_case(n: int = 120, seed: int = 0, *, n_points: int = 64) -> Case:
    """Pressure-driven channel flow: ``u(y) = (G/2)·y·(H − y)``, the exact steady solution.

    Two parameters, and a field family that is **rank one**: sampled at ``y = s·H`` the profile is
    ``u = (G·H²/2)·s(1−s)``, one shape scaled by a number. That is deliberate, and it is what makes the case a check on
    the harness rather than on the models: the analytic candidate below predicts it exactly, so a row with an error
    above 1e-12 means the leaderboard is measuring something other than what it says.

    It is also why a POD plus a *linear* map from ``(G, H)`` cannot be exact -- the scale ``G·H²/2`` is not linear in
    its inputs -- and that gap between "the basis spans the family" and "the parameter map recovers it" is exactly
    what this table exists to show."""
    rng = np.random.default_rng(seed)
    gradient = rng.uniform(1.0, 4.0, size=(n, 1))       # G: pressure gradient over viscosity
    gap = rng.uniform(0.5, 1.5, size=(n, 1))            # H: distance between the plates
    s = np.linspace(0.0, 1.0, n_points)
    fields = (gradient * gap ** 2 / 2.0) * (s * (1.0 - s))            # (n, n_points)
    order = rng.permutation(n)
    cut = int(0.75 * n)
    train, test = order[:cut], order[cut:]
    design = np.hstack([gradient, gap])
    return Case(name="channel", x_train=design[train], y_train=fields[train],
                x_test=design[test], y_test=fields[test], tolerance=0.01,
                residual=_channel_residual,
                note="exact steady solution; rank-one field family with a nonlinear scale, so the analytic candidate "
                     "is exact and a linear parameter map is not")


def _channel_residual(prediction: np.ndarray, design: np.ndarray, n_points: int | None = None) -> float:
    """``|u'' + G|`` normalised by ``G``: zero for the exact solution, whatever the parameters are.

    The grid is ``y = s·H`` with ``s`` uniform in ``[0, 1]``, so ``dy = H/(n_points−1)`` and the second difference
    carries the gap -- a residual computed in the normalised coordinate would be off by ``H²`` and would call a wrong
    field exact."""
    gradient = np.asarray(design, dtype=np.float64)[:, 0:1]
    gap = np.asarray(design, dtype=np.float64)[:, 1:2]
    n_points = int(n_points or prediction.shape[-1])
    dy = gap / (n_points - 1)
    second = (prediction[:, 2:] - 2.0 * prediction[:, 1:-1] + prediction[:, :-2]) / dy ** 2
    return float(np.mean(np.abs(second + gradient)) / max(float(np.mean(np.abs(gradient))), 1e-12))


# ── candidates ──────────────────────────────────────────────────────────────────────────────────────────────
class Candidate:
    """A model the leaderboard can train and score: ``fit(x, y)`` and ``predict(x)`` on flat arrays."""

    name = "candidate"

    def fit(self, x: np.ndarray, y: np.ndarray) -> Candidate:      # pragma: no cover - interface
        raise NotImplementedError

    def predict(self, x: np.ndarray) -> np.ndarray:                # pragma: no cover - interface
        raise NotImplementedError


class ConstantModel(Candidate):
    """The mean field of the training rows: the floor every model has to beat, and one of them does not."""

    name = "constant"

    def __init__(self) -> None:
        self.value: np.ndarray | None = None

    def fit(self, x, y):
        self.value = np.asarray(y).mean(axis=0, keepdims=True)
        return self

    def predict(self, x):
        return np.repeat(self.value, len(x), axis=0)


class PODModel(Candidate):
    """Proper orthogonal decomposition: an SVD of the training fields, regressed on the parameters.

    The baseline that separates "learned the parameter" from "learned the mean": with ``rank`` modes and a linear map
    from parameters to coefficients it is the cheapest model that uses the physics of the family at all."""

    name = "pod"

    def __init__(self, rank: int = 4) -> None:
        self.rank = int(rank)
        self.name = f"pod-{self.rank}"
        self.mean: np.ndarray | None = None
        self.modes: np.ndarray | None = None
        self.coef: np.ndarray | None = None

    def fit(self, x, y):
        y = np.asarray(y, dtype=np.float64)
        x = np.asarray(x, dtype=np.float64)
        self.mean = y.mean(axis=0, keepdims=True)
        u, s, vt = np.linalg.svd(y - self.mean, full_matrices=False)
        rank = max(1, min(self.rank, len(s)))
        self.modes = vt[:rank]                                     # (rank, m)
        coefficients = (y - self.mean) @ self.modes.T               # (n, rank)
        design = np.hstack([np.ones((len(x), 1)), x])
        self.coef, *_ = np.linalg.lstsq(design, coefficients, rcond=None)
        return self

    def predict(self, x):
        design = np.hstack([np.ones((len(x), 1)), np.asarray(x, dtype=np.float64)])
        return self.mean + (design @ self.coef) @ self.modes


class KNNModel(Candidate):
    """The field of the nearest training design: the cheapest model that uses the geometry/parameter at all."""

    name = "knn"

    def __init__(self, k: int = 1) -> None:
        self.k = int(k)
        self.name = f"knn-{self.k}"
        self.x: np.ndarray | None = None
        self.y: np.ndarray | None = None

    def fit(self, x, y):
        self.x = np.asarray(x, dtype=np.float64)
        self.y = np.asarray(y, dtype=np.float64)
        return self

    def predict(self, x):
        x = np.asarray(x, dtype=np.float64)
        scale = self.x.std(axis=0) + 1e-12
        distance = (((x[:, None, :] - self.x[None, :, :]) / scale) ** 2).sum(axis=-1)
        nearest = np.argsort(distance, axis=1)[:, : self.k]
        return self.y[nearest].mean(axis=1)


class RidgeModel(Candidate):
    """A linear map from the parameters to the field: the "did you need a network at all" control."""

    name = "ridge"

    def __init__(self, alpha: float = 1e-8) -> None:
        self.alpha = float(alpha)
        self.weights: np.ndarray | None = None

    def fit(self, x, y):
        x = np.asarray(x, dtype=np.float64)
        design = np.hstack([np.ones((len(x), 1)), x])
        gram = design.T @ design + self.alpha * np.eye(design.shape[1])
        self.weights = np.linalg.solve(gram, design.T @ np.asarray(y, dtype=np.float64))
        return self

    def predict(self, x):
        design = np.hstack([np.ones((len(x), 1)), np.asarray(x, dtype=np.float64)])
        return design @ self.weights


class MLPModel(Candidate):
    """A small torch MLP: the non-linear candidate, and the one whose cost differs from the matrix models'."""

    name = "mlp"

    def __init__(self, hidden: int = 32, epochs: int = 200, lr: float = 1e-2, seed: int = 0, device: str = "cpu"):
        self.hidden, self.epochs, self.lr, self.seed, self.device = int(hidden), int(epochs), float(lr), int(seed), device
        self.name = f"mlp-{self.hidden}"
        self.net = None
        self.scale = None

    def fit(self, x, y):
        import torch

        torch.manual_seed(self.seed)
        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        self.scale = (x.mean(axis=0), x.std(axis=0) + 1e-8), (y.mean(axis=0), y.std() + 1e-8)
        (xm, xs), (ym, ys) = self.scale
        self.net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], self.hidden), torch.nn.Tanh(),
                                       torch.nn.Linear(self.hidden, y.shape[1])).to(self.device)
        optimiser = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        xt = torch.from_numpy((x - xm) / xs).to(self.device)
        yt = torch.from_numpy((y - ym) / ys).to(self.device)
        for _ in range(self.epochs):
            optimiser.zero_grad()
            loss = torch.nn.functional.mse_loss(self.net(xt), yt)
            loss.backward()
            optimiser.step()
        return self

    def predict(self, x):
        import torch

        (xm, xs), (ym, ys) = self.scale
        with torch.no_grad():
            out = self.net(torch.from_numpy((np.asarray(x, dtype=np.float32) - xm) / xs).to(self.device))
        return out.cpu().numpy() * ys + ym

class ExactChannelModel(Candidate):
    """The analytic solution as a candidate: it exists to be the row that proves the measurement.

    If this row is not at ``1e-12`` something upstream is wrong -- the split, the sampling grid or the residual -- and
    every other row in the table is then a number about the harness, not about a model.
    """

    name = "analytic"

    def __init__(self, n_points: int = 64) -> None:
        self.n_points = int(n_points)

    def fit(self, x, y):
        return self

    def predict(self, x):
        s = np.linspace(0.0, 1.0, self.n_points)
        gradient = np.asarray(x, dtype=np.float64)[:, 0:1]
        gap = np.asarray(x, dtype=np.float64)[:, 1:2]
        return (gradient * gap ** 2 / 2.0) * (s * (1.0 - s))




# ── measurement ─────────────────────────────────────────────────────────────────────────────────────────────
@dataclass
class Row:
    """One line of the table. Every field is measured here; none is supplied by the model."""

    name: str
    relative_l2: float
    generalization_gap: float
    peak_memory_mb: float
    train_seconds: float
    latency_ms: float
    speedup: float
    physics_residual: float
    params: int = 0
    note: str = ""

    def as_row(self) -> dict[str, Any]:
        """Return JSON-compatible metrics; unavailable or nonfinite numbers are null."""
        return {
            key: None if isinstance(value, float) and not math.isfinite(value) else value
            for key, value in asdict(self).items()
        }


def _relative_l2(prediction: np.ndarray, truth: np.ndarray) -> float:
    prediction, truth = np.asarray(prediction, np.float64), np.asarray(truth, np.float64)
    denominator = float(np.sqrt(np.sum(truth ** 2)))
    return float(np.sqrt(np.sum((prediction - truth) ** 2)) / max(denominator, 1e-12))


def measure(candidate: Candidate, case: Case, *, device: str = "cpu") -> Row:
    """Fit ``candidate`` on the training rows and measure the seven numbers on the held-out ones."""
    import torch

    tracemalloc.start()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    candidate.fit(case.x_train, case.y_train)
    train_seconds = time.perf_counter() - start
    _, peak_python = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_cuda = (torch.cuda.max_memory_allocated() / 2 ** 20) if (device == "cuda" and torch.cuda.is_available()) else 0.0

    start = time.perf_counter()
    prediction = np.asarray(candidate.predict(case.x_test), dtype=np.float64)
    latency_ms = (time.perf_counter() - start) * 1e3

    training_error = _relative_l2(candidate.predict(case.x_train), case.y_train)
    test_error = _relative_l2(prediction, case.y_test)
    params = sum(p.numel() for p in getattr(getattr(candidate, "net", None), "parameters", lambda: [])())
    residual = (float(case.residual(prediction, case.x_test)) if case.residual is not None
                else float("nan"))
    speedup = float("nan")
    if case.solver_seconds:
        speedup = case.solver_seconds / max(latency_ms / 1e3, 1e-12)
    return Row(name=candidate.name, relative_l2=test_error, generalization_gap=test_error - training_error,
               peak_memory_mb=max(peak_python, peak_cuda) / 2 ** 20, train_seconds=train_seconds,
               latency_ms=latency_ms, speedup=speedup, physics_residual=residual, params=int(params))


def leaderboard(rows: Sequence[Row]) -> tuple[list[dict[str, Any]], str]:
    """The table, sorted by held-out error, as records and as markdown."""
    ordered = sorted(rows, key=lambda r: r.relative_l2)
    header = ("| model | rel-L2 | gap | mem MB | train s | latency ms | speedup | residual | params |\n"
              "|---|---|---|---|---|---|---|---|---|")
    lines = [header]
    for row in ordered:
        speedup = "—" if np.isnan(row.speedup) else f"{row.speedup:.1f}×"
        residual = "—" if np.isnan(row.physics_residual) else f"{row.physics_residual:.2e}"
        lines.append(f"| {row.name} | {row.relative_l2:.4f} | {row.generalization_gap:+.4f} | "
                     f"{row.peak_memory_mb:.1f} | {row.train_seconds:.2f} | {row.latency_ms:.2f} | {speedup} | "
                     f"{residual} | {row.params} |")
    return [row.as_row() for row in ordered], "\n".join(lines)


def _report_json(case_name: str, tolerance: float, records: list[dict[str, Any]]) -> str:
    """Serialize a strict JSON artifact; nonfinite row metrics belong in null fields."""
    return json.dumps({"case": case_name, "tolerance": tolerance, "rows": records},
                      indent=1, allow_nan=False) + "\n"


# ── command line ───────────────────────────────────────────────────────────────────────────────────────────
def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Compare models on one field case and write the table.")
    parser.add_argument("--case", default="channel", choices=["channel"])
    parser.add_argument("--out", default="/tmp/lpm-leaderboard")
    parser.add_argument("--solver-seconds", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=200)
    args = parser.parse_args(list(argv) if argv is not None else None)

    case = channel_case(n_points=64)
    if args.solver_seconds:
        case.solver_seconds = float(args.solver_seconds)
    candidates = [ExactChannelModel(n_points=64), ConstantModel(), KNNModel(), RidgeModel(), PODModel(rank=1),
                  PODModel(rank=2), MLPModel(hidden=32, epochs=args.epochs),
                  MLPModel(hidden=64, epochs=args.epochs)]
    rows = [measure(candidate, case) for candidate in candidates]
    records, table = leaderboard(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "leaderboard.json").write_text(_report_json(case.name, case.tolerance, records), encoding="utf-8")
    (out / "leaderboard.md").write_text(table + "\n", encoding="utf-8")
    print(table)
    best = min(row.relative_l2 for row in rows)
    print(f"\nbest {best:.4f} against tolerance {case.tolerance}: {'passes' if best <= case.tolerance else 'fails'}")
    print(f"written to {out}")
    return 0


if __name__ == "__main__":                                                  # pragma: no cover
    raise SystemExit(main())
