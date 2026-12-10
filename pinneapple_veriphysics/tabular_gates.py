"""Physical gates for a surrogate that has no gradient and no field (#1953).

:mod:`pinneapple_veriphysics.surrogate_gates` asks a *field* model whether it respects its equation: it differentiates
the prediction with finite differences and measures what is left unbalanced. A gradient-boosted model of four
engineering quantities has no field to differentiate and no equation to discretise, and the honest consequence is not
that it cannot be verified -- it is that a different set of questions can be asked and one of them, the PDE residual,
cannot.

Five questions are asked here, each answering ``passed``, ``failed``, ``inconclusive`` or ``unsupported``:

``held_out_error``
    the relative L2 of the prediction over rows the model never saw. Without a held-out split it is
    *inconclusive* -- scoring a model on its own training rows is not an error, it is a number with no meaning.
``physical_bounds``
    every prediction against the hard limits of the quantity it claims to predict, read from
    :data:`pinneapple_data.physical_units.QUANTITIES` (a mass cannot be negative, an absolute temperature cannot sit
    below 0 K). Values outside those limits are impossible, so a single one fails the gate.
``conservation``
    the conserved integral, computed from the model's own predictions through a callable the caller supplies (a sum
    of outlet mass flows, an energy balance residual). Without the callable the gate is *unsupported*, never
    *passed*.
``domain_of_validity``
    the share of evaluation rows that fall outside the envelope the model was trained on. Reported as a fraction
    with a tolerance, because a model outside its envelope is not wrong, it is unanswerable.
``pde_residual``
    **unsupported**, with the reason stated in the evidence: a tabular model has no reconstructed field for a
    numerical operator to act on, and claiming otherwise would be the one thing this package refuses to do.

The evidence is machine-readable (:meth:`TabularGateReport.to_dict`) and can be sealed into an ``EvidenceLedger``
with :meth:`TabularGateReport.record`, so a review (:mod:`pinneapple_data.review`) can cite exactly which gates ran
and what they returned.
"""
from __future__ import annotations

import datetime as _dt
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from pinneapple_data.physical_units import QUANTITIES

__all__ = ["TabularGateResult", "TabularGateReport", "run_tabular_gates", "STATUSES", "TRAINING_ENVELOPE"]

STATUSES = ("passed", "failed", "inconclusive", "unsupported")


@dataclass
class TabularGateResult:
    """One question and one of four answers, never a boolean squeeze of three states.

    ``inconclusive`` and ``unsupported`` are different and the difference matters to a reviewer: the first says the
    check could not decide with what it was given, the second says the check does not apply to this kind of model.
    Only ``passed`` is a pass; everything else keeps a model in the candidate state.
    """

    check_id: str
    status: str
    value: float | None = None
    tolerance: float | None = None
    detail: str = ""
    tool: str = "pinneapple_veriphysics.tabular_gates"

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"status '{self.status}' is not one of {STATUSES}")

    @property
    def passed(self) -> bool:
        return self.status == "passed"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TabularGateReport:
    model: str = ""
    results: list[TabularGateResult] = field(default_factory=list)

    def get(self, check_id: str) -> TabularGateResult | None:
        return next((r for r in self.results if r.check_id == check_id), None)

    @property
    def ok(self) -> bool:
        """True only when every gate that was asked ran and passed. ``unsupported`` is not a pass."""
        return bool(self.results) and all(r.passed for r in self.results)

    @property
    def failed(self) -> list[str]:
        return [r.check_id for r in self.results if r.status == "failed"]

    @property
    def undecided(self) -> list[str]:
        return [r.check_id for r in self.results if r.status in ("inconclusive", "unsupported")]

    def summary(self) -> str:
        width = max((len(r.check_id) for r in self.results), default=8)
        lines = [f"tabular gates for {self.model or 'a model'}"]
        for r in self.results:
            value = "" if r.value is None else f"{r.value:.4g}"
            tol = "" if r.tolerance is None else f" tol {r.tolerance:.3g}"
            lines.append(f"  {r.check_id:<{width}}  {r.status:<12} {value:<10}{tol} {r.detail}")
        state = "ok" if self.ok else "NOT ok"
        tail = ""
        if self.failed:
            tail += f"; failed: {', '.join(self.failed)}"
        if self.undecided:
            tail += f"; not decided: {', '.join(self.undecided)}"
        lines.append(f"  -> {state}{tail}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {"model": self.model, "ok": self.ok, "failed": self.failed, "undecided": self.undecided,
                "gates": [r.to_dict() for r in self.results]}

    def record(self, ledger, *, inputs_sha256: str, tool_version: str = "1") -> list[Any]:
        """Seal every gate into an ``EvidenceLedger`` -- including the ones that did not decide, with their status."""
        stamp = _now()
        out = []
        for r in self.results:
            out.append(ledger.record(
                f"tabular/{r.check_id}", passed=r.passed, inputs_sha256=inputs_sha256,
                outputs={"status": r.status, "value": r.value, "tolerance": r.tolerance, "detail": r.detail,
                         "model": self.model},
                started_at=stamp, finished_at=stamp, name=r.check_id, category="verification",
                tool=r.tool, tool_version=tool_version))
        return out


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


#: A fixed sentinel: a model with no declared envelope cannot be checked for one, and must not silently pass.
TRAINING_ENVELOPE = "training_envelope"


def run_tabular_gates(model: Any, *, X_test: Any = None, y_test: Any = None,
                      target_units: Mapping[str, str] | None = None,
                      envelope: Mapping[str, tuple[float, float]] | None = None,
                      conservation: Callable[[np.ndarray], np.ndarray] | None = None,
                      conservation_tolerance: float = 1e-2,
                      error_tolerance: float = 5e-2, ood_tolerance: float = 0.0,
                      gates: Sequence[str] = ("held_out_error", "physical_bounds", "conservation",
                                              "domain_of_validity", "pde_residual"),
                      name: str = "") -> TabularGateReport:
    """Run the physical gates over a fitted estimator.

    ``envelope`` maps a feature name (or a column index for an unnamed model) to its ``(low, high)`` training range;
    pass ``model_training_envelope(X_train)`` to build it from the training matrix. ``conservation`` takes the
    prediction matrix and returns the variable that should be conserved over the rows -- the residual of a mass or
    energy balance, for instance -- so that the gate measures the drift rather than a guess at it.
    """
    labels = tuple(getattr(getattr(model, "metadata", None), "target_names", ()) or ())
    report = TabularGateReport(model=name or (labels[0] if len(labels) == 1 else "estimator"))
    for gate in gates:
        if gate == "held_out_error":
            result = _held_out_error(model, X_test, y_test, error_tolerance, labels)
        elif gate == "physical_bounds":
            result = _physical_bounds(model, X_test, y_test, labels, target_units)
        elif gate == "conservation":
            result = _conservation(model, X_test, conservation, conservation_tolerance)
        elif gate == "domain_of_validity":
            result = _domain_of_validity(model, X_test, envelope, ood_tolerance)
        elif gate == "pde_residual":
            result = TabularGateResult(
                "pde_residual", "unsupported", None, None,
                "a tabular model predicts quantities, not a field: there is no reconstruction for a numerical "
                "operator to differentiate, so a PDE residual cannot be evaluated on it. Use "
                "pinneapple_veriphysics.surrogate_gates for a field model.")
        else:
            raise ValueError(f"unknown gate '{gate}'; known: held_out_error, physical_bounds, conservation, "
                             "domain_of_validity, pde_residual")
        report.results.append(result)
    return report


def model_training_envelope(X_train: Any, feature_names: Sequence[str] | None = None
                            ) -> dict[str, tuple[float, float]]:
    """The ``(low, high)`` of every training column, which is the envelope a prediction is inside or outside of."""
    matrix = np.asarray(X_train, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix.reshape(-1, 1)
    names = tuple(feature_names or (f"x{i}" for i in range(matrix.shape[1])))
    return {name: (float(np.min(matrix[:, i])), float(np.max(matrix[:, i]))) for i, name in enumerate(names)}


# ── the gates ─────────────────────────────────────────────────────────────────────────────────────────────
def _held_out_error(model: Any, X_test: Any, y_test: Any, tolerance: float,
                    labels: Sequence[str]) -> TabularGateResult:
    if X_test is None or y_test is None:
        return TabularGateResult("held_out_error", "inconclusive", None, tolerance,
                                 "no held-out rows were supplied: a score on the training rows would measure the fit, "
                                 "not the model")
    truth = np.asarray(y_test, dtype=np.float64)
    if truth.ndim == 1:
        truth = truth.reshape(-1, 1)
    prediction = np.asarray(model.predict(X_test), dtype=np.float64)
    if prediction.shape != truth.shape:
        return TabularGateResult("held_out_error", "inconclusive", None, tolerance,
                                 f"the model returned {prediction.shape} for targets of {truth.shape}")
    denominator = float(np.linalg.norm(truth.ravel()))
    if denominator == 0.0:
        return TabularGateResult("held_out_error", "inconclusive", None, tolerance,
                                 "the held-out targets are identically zero: a relative error has no meaning")
    error = float(np.linalg.norm((prediction - truth).ravel()) / denominator)
    worst = ""
    if truth.shape[1] > 1:
        per_target = []
        for j in range(truth.shape[1]):
            scale = float(np.linalg.norm(truth[:, j]))
            per_target.append((labels[j] if j < len(labels) else f"y{j}",
                               float(np.linalg.norm(prediction[:, j] - truth[:, j]) / scale) if scale else None))
        worst = "; per target: " + ", ".join(f"{n} {v:.3g}" if v is not None else f"{n} n/a"
                                             for n, v in per_target)
    return TabularGateResult("held_out_error", "passed" if error <= tolerance else "failed", error, tolerance,
                             f"relative L2 over {len(truth)} held-out rows{worst}")


def _physical_bounds(model: Any, X_test: Any, y_test: Any, labels: Sequence[str],
                     target_units: Mapping[str, str] | None) -> TabularGateResult:
    if X_test is None:
        return TabularGateResult("physical_bounds", "inconclusive", None, None,
                                 "no rows were supplied, so no prediction was checked against a limit")
    prediction = np.asarray(model.predict(X_test), dtype=np.float64)
    if prediction.ndim == 1:
        prediction = prediction.reshape(-1, 1)
    units = dict(target_units or {})
    impossible: list[str] = []
    checked = 0
    for j in range(prediction.shape[1]):
        label = labels[j] if j < len(labels) else f"y{j}"
        quantity = QUANTITIES.get(units.get(label, "")) if units.get(label) in QUANTITIES else \
            QUANTITIES.get(label) if label in QUANTITIES else None
        if quantity is None:
            continue
        low, high = quantity.hard
        column = prediction[:, j][np.isfinite(prediction[:, j])]
        if not column.size:
            continue
        checked += 1
        if low is not None and column.min() < low:
            impossible.append(f"'{label}' reaches {column.min():.4g} {quantity.si_unit}, below the physical "
                              f"minimum {low:.4g}")
        if high is not None and column.max() > high:
            impossible.append(f"'{label}' reaches {column.max():.4g} {quantity.si_unit}, above the physical "
                              f"maximum {high:.4g}")
    if impossible:
        return TabularGateResult("physical_bounds", "failed", None, None, "; ".join(impossible))
    if not checked:
        return TabularGateResult("physical_bounds", "inconclusive", None, None,
                                 f"no target names a quantity this library knows (targets: {list(labels)}); pass "
                                 "target_units= mapping each target to its physical_units quantity name "
                                 f"({', '.join(sorted(QUANTITIES))} are understood)")
    return TabularGateResult("physical_bounds", "passed", None, None,
                             f"{checked} target(s) inside their hard physical limits")


def _conservation(model: Any, X_test: Any, conservation: Callable[[np.ndarray], np.ndarray] | None,
                  tolerance: float) -> TabularGateResult:
    if conservation is None:
        return TabularGateResult("conservation", "unsupported", None, tolerance,
                                 "no conserved observable was supplied. A tabular model has no field to integrate, so "
                                 "conservation can only be checked through an observable the caller defines "
                                 "(conservation=callable(predictions) -> relative imbalances)")
    if X_test is None:
        return TabularGateResult("conservation", "inconclusive", None, tolerance,
                                 "a conserved observable was supplied but no rows to evaluate it on")
    prediction = np.asarray(model.predict(X_test), dtype=np.float64)
    residual = np.asarray(conservation(prediction), dtype=np.float64).ravel()
    residual = residual[np.isfinite(residual)]
    if not residual.size:
        return TabularGateResult("conservation", "inconclusive", None, tolerance,
                                 "the conserved observable returned no finite value")
    drift = float(np.max(np.abs(residual)))
    return TabularGateResult("conservation", "passed" if drift <= tolerance else "failed", drift, tolerance,
                             f"largest imbalance of the supplied observable over {residual.size} rows, already "
                             "relative to the quantity it conserves")


def _domain_of_validity(model: Any, X_test: Any, envelope: Mapping[str, tuple[float, float]] | None,
                        tolerance: float) -> TabularGateResult:
    if envelope is None:
        return TabularGateResult("domain_of_validity", "inconclusive", None, tolerance,
                                 "no training envelope was supplied; pass envelope=model_training_envelope(X_train) "
                                 "or the model cannot be told from one that is outside its own domain")
    if X_test is None:
        return TabularGateResult("domain_of_validity", "inconclusive", None, tolerance,
                                 "no rows were supplied to place against the envelope")
    matrix = np.asarray(X_test, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix.reshape(-1, 1)
    names = tuple(getattr(getattr(model, "metadata", None), "feature_names", ()) or ())
    outside = np.zeros(len(matrix), dtype=bool)
    used = 0
    for j in range(matrix.shape[1]):
        key = names[j] if j < len(names) else f"x{j}"
        bounds = envelope.get(key) or envelope.get(j)
        if bounds is None:
            continue
        used += 1
        low, high = bounds
        outside |= (matrix[:, j] < low) | (matrix[:, j] > high)
    if used == 0:
        return TabularGateResult("domain_of_validity", "inconclusive", None, tolerance,
                                 f"the envelope names none of the model's features ({names or 'unnamed'}); it is not "
                                 "a statement about this model")
    fraction = float(outside.mean())
    return TabularGateResult("domain_of_validity", "passed" if fraction <= tolerance else "failed", fraction,
                             tolerance,
                             f"{int(outside.sum())} of {len(matrix)} rows outside the training envelope")
