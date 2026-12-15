"""One prediction contract for a learned model: the value, its uncertainty, and whether the question is inside the
envelope the model was trained for.

Every surrogate answers some questions well and others not at all, and the difference is never in the architecture:
it is in the inputs it saw. :class:`GuardedPredictor` puts the three answers of a prediction in one object:

- ``value`` and ``std`` (with ``lower`` / ``upper`` at the nominal level) from any
  :class:`~pinneapple_analysis.uncertainty.heads.MeanStdHead`;
- ``in_domain`` per case, from an :class:`~pinneapple_analysis.uncertainty.applicability.ApplicabilityDomain`
  fitted on the training inputs (range, convex hull, k-NN density);
- ``source`` per case: answered by the model, by the attached solver, or refused -- and one **audit record per
  fallback**, written as a JSON line when ``audit_path`` is set, so the cases the surrogate could not answer leave a
  trail (who answered, for which design, and why the model stepped aside).

Out of the domain the default is to refuse. With ``solver=`` attached the cases the model cannot answer are solved by
the high-fidelity code instead, and the returned arrays mix the two sources with ``source`` saying which is which:
a silent extrapolation is never returned, and neither is a solver answer passed off as a surrogate one.

    from pinneapple_analysis.uncertainty.heads import EnsembleHead
    from pinneapple_analysis.uncertainty.prediction import GuardedPredictor
    predictor = GuardedPredictor(EnsembleHead(members), domain, solver=fem_solve, audit_path="fallbacks.jsonl")
    out = predictor.predict(designs)                 # out.value, out.std, out.in_domain, out.source
"""
from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["Prediction", "GuardedPredictor", "OutsideEnvelope", "append_audit"]


class OutsideEnvelope(RuntimeError):
    """Raised when a case lies outside the model's applicability envelope and no solver is attached."""


def _z(level: float) -> float:
    from scipy.stats import norm
    return float(norm.ppf(0.5 + level / 2.0))


def append_audit(path: str, record: dict) -> dict:
    """Append one JSON line to ``path`` (the audit trail of the virtual ccx and of every guarded predictor) and
    return the record; creates the directory when it does not exist."""
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)
    rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **record}
    with open(path, "a") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    return rec


@dataclass
class Prediction:
    """Values, widths, the domain flag and where each case was answered. Arrays are per case; ``value`` keeps the
    model's output shape after the leading case axis."""
    value: np.ndarray
    std: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    in_domain: np.ndarray
    status: np.ndarray
    distance: np.ndarray
    source: np.ndarray
    level: float
    name: str = "model"
    X: np.ndarray = field(default=None, repr=False)

    @property
    def out_of_domain(self) -> np.ndarray:
        return ~self.in_domain

    @property
    def n_cases(self) -> int:
        return int(self.in_domain.size)

    def count(self, source: str) -> int:
        """How many cases were answered by ``source`` (``"model"``, ``"solver"`` or ``"refused"``)."""
        return int(np.sum(self.source == source))

    def covered(self, y: Any) -> float:
        """Fraction of the true values inside ``[lower, upper]``: the coverage of this batch, which is only
        meaningful on cases the model answered (``source == "model"``)."""
        t = np.asarray(y.detach().cpu().numpy() if hasattr(y, "detach") else y, dtype=float)
        ok = (t >= self.lower) & (t <= self.upper)
        return float(np.mean(ok[self.in_domain])) if self.in_domain.any() else 0.0

    def to_dict(self) -> dict:
        """A JSON-ready summary (counts and the out-of-domain cases), not the whole field."""
        rows = np.nonzero(self.out_of_domain)[0]
        return {"name": self.name, "level": self.level, "n_cases": self.n_cases,
                "from_model": self.count("model"), "from_solver": self.count("solver"),
                "refused": self.count("refused"),
                "out_of_domain": [{"row": int(i), "status": str(self.status[i]),
                                   "distance": float(self.distance[i])} for i in rows],
                "in_domain": self.in_domain.astype(bool).tolist()}

    def __repr__(self) -> str:  # pragma: no cover
        return (f"Prediction({self.name}: {self.n_cases} cases, model {self.count('model')}, "
                f"solver {self.count('solver')}, refused {self.count('refused')}, level {self.level:g})")


class GuardedPredictor:
    """A mean/std head plus an applicability envelope: ``predict(X)`` answers, flags and -- when it must -- refuses.

    Parameters
    ----------
    head:
        Any object with ``mean_std(X) -> (mean, std)`` (see
        :mod:`pinneapple_analysis.uncertainty.heads`) and an optional ``level``.
    envelope:
        Any object with ``check(X) -> (in_domain, distance)`` (see
        :class:`~pinneapple_analysis.uncertainty.applicability.ApplicabilityDomain`) and optionally ``assess``.
    level:
        Nominal level of the interval; defaults to the head's.
    solver:
        High-fidelity answer for the cases outside the envelope: ``solver(X) -> values`` or
        ``solver(X) -> (values, std)``. Without it, those cases are refused.
    on_out_of_domain:
        ``"refuse"`` (raise :class:`OutsideEnvelope`; the default without a solver), ``"solver"`` (answer those
        cases with ``solver``; the default with one) or ``"nan"`` (leave them NaN and flagged, for a batch study
        that filters them afterwards).
    audit_path:
        JSON-lines file where one record is appended per fallback (and per refusal). Without it the records are
        kept in :attr:`audit` only.
    """

    def __init__(self, head: Any, envelope: Any, *, level: float | None = None, solver: Callable | None = None,
                 on_out_of_domain: str | None = None, audit_path: str | None = None,
                 name: str | None = None) -> None:
        self.head = head
        self.envelope = envelope
        self.level = float(level if level is not None else getattr(head, "level", 0.9))
        self.solver = solver
        mode = on_out_of_domain or ("solver" if solver is not None else "refuse")
        if mode not in ("refuse", "solver", "nan"):
            raise ValueError(f"on_out_of_domain must be 'refuse', 'solver' or 'nan'; got {mode!r}")
        if mode == "solver" and solver is None:
            raise ValueError("on_out_of_domain='solver' needs a solver= callable")
        if not 0.0 < self.level < 1.0:
            raise ValueError(f"level must be in (0, 1); got {self.level}")
        self.on_out_of_domain = mode
        self.audit_path = audit_path
        self.name = name or getattr(head, "name", "model")
        self.audit: list[dict] = []

    def _record(self, event: str, X2: np.ndarray, rows: np.ndarray, status: np.ndarray,
                reasons: list) -> dict:
        rec = {"model": self.name, "event": event, "level": self.level, "n_cases": int(len(X2)),
               "rows": [int(i) for i in rows], "status": [str(status[i]) for i in rows],
               "out_of_range_variables": [reasons[i] if isinstance(reasons, list) else None for i in rows],
               "solver": getattr(self.solver, "__name__", type(self.solver).__name__) if self.solver else None,
               "action": self.on_out_of_domain}
        self.audit.append(rec)
        if self.audit_path:
            append_audit(self.audit_path, rec)
        return rec

    def predict(self, X: Any) -> Prediction:
        """Values, intervals and the domain flag for every case (see the module docstring for the out-of-domain
        behaviour)."""
        X2 = np.atleast_2d(np.asarray(X, dtype=float))
        in_domain, distance = self.envelope.check(X2)
        info = self.envelope.assess(X2) if hasattr(self.envelope, "assess") else {}
        status = np.asarray(info.get("status", np.where(in_domain, "inside", "outside")))
        reasons = info.get("out_of_range", [None] * len(X2))
        rows = np.nonzero(~in_domain)[0]
        source = np.where(in_domain, "model", "solver" if self.on_out_of_domain == "solver" else "refused")
        value = np.full((len(X2),), np.nan)
        std = np.full((len(X2),), np.nan)

        def fill(idx: np.ndarray, vals: Any, widths: Any) -> None:
            nonlocal value, std
            v = np.asarray(vals, dtype=float)
            s = np.full(v.shape, np.nan) if widths is None else np.asarray(widths, dtype=float)
            if value.shape[1:] != v.shape[1:]:                  # the first answer fixes the output shape
                value = np.full((len(X2),) + v.shape[1:], np.nan)
                std = np.full_like(value, np.nan)
            value[idx], std[idx] = v, s

        if in_domain.any():
            fill(np.nonzero(in_domain)[0], *self.head.mean_std(X2[in_domain]))
        if rows.size:
            event = "refused" if self.on_out_of_domain == "refuse" else "fallback"
            self._record(event, X2, rows, status, reasons)
            if self.on_out_of_domain == "refuse":
                raise OutsideEnvelope(
                    f"{self.name}: {rows.size} of {len(X2)} cases outside the applicability envelope "
                    f"(rows {rows[:8].tolist()}{' ...' if rows.size > 8 else ''}, status "
                    f"{sorted(set(str(status[i]) for i in rows))}); attach a solver to answer them, or use "
                    f"on_out_of_domain='nan' to keep them flagged in the batch")
            if self.on_out_of_domain == "solver":
                out = self.solver(X2[rows])
                if isinstance(out, tuple):
                    fill(rows, out[0], out[1])
                else:
                    fill(rows, out, None)
        z = _z(self.level)
        return Prediction(value=value, std=std, lower=value - z * std, upper=value + z * std,
                          in_domain=np.asarray(in_domain, bool), status=status, distance=distance,
                          source=source, level=self.level, name=self.name, X=X2)

    def __repr__(self) -> str:  # pragma: no cover
        return (f"GuardedPredictor({self.name!r}, level={self.level:g}, on_out_of_domain={self.on_out_of_domain!r},"
                f" solver={self.solver is not None}, audit={self.audit_path!r})")
