"""The VeriPhysics gates over a field prediction, one field of a run at a time.

A field surrogate is scored by ``ModelScore`` (relative L2 per geometry, bootstrap interval, pooled R²), but a number
is not a decision: the gates are. This module asks them on the prediction a run **saved** — the model that is on the
leaderboard, not a model retrained here, which would be another model with the same configuration.

The rule of the gates is the package's and is not softened here: a gate that cannot be asked is reported as *not
asked*, and the verdict is ``APPROVED`` only when every requested gate passed. ``FAILED`` wins over ``NOT ASSESSED``
when both happen, because a failure is a fact and a silence is not.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

__all__ = ["GATE_ALIASES", "verify_predictions", "verify_saved_run"]

#: the words a caller may use for a gate, mapped to the package's ``check_id``
GATE_ALIASES = {"acuracia": "accuracy", "contorno": "boundary", "residuo": "residual", "conservacao": "conservation",
                "conservação": "conservation"}

APPROVED = "APPROVED"
FAILED = "FAILED"
NOT_ASSESSED = "NOT ASSESSED"


def gate_ids(gates: Sequence[str] | str) -> tuple[str, ...]:
    """The gate identifiers to ask, with the friendly aliases resolved (``acuracia`` → ``accuracy``)."""
    names = [gates] if isinstance(gates, str) else list(gates)
    out = tuple(GATE_ALIASES.get(str(g).strip().lower(), str(g).strip()) for g in names if str(g).strip())
    if not out:
        raise ValueError("at least one gate has to be asked: accuracy, boundary, residual or conservation")
    return out


def verify_predictions(spec: Any, predicted: Any, reference: Any, *, fields: Sequence[str] | None = None,
                       tolerance: float = 0.05, gates: Sequence[str] | str = ("accuracy",),
                       model: str = "surrogate", cases: Sequence[str] = ()) -> dict[str, Any]:
    """Ask the gates on ``predicted`` against ``reference``, one field at a time.

    ``predicted`` and ``reference`` are both ``(n_points, n_fields)`` — the concatenation over the compared cases, in
    the order of ``fields``. Returns ``{"verdict", "model", "tolerance", "cases", "fields", "gates", "reason"}``, where
    each gate row is ``{"field", "unit", "gate", "passed", "value", "tolerance", "detail"}`` and ``passed`` is ``None``
    for a gate the package could not answer."""
    from pinneapple_data.schema.bundle import PhysicsDataBundle
    from pinneapple_data.schema.models import Field
    from pinneapple_veriphysics.surrogate_gates import run_surrogate_gates

    names = [str(n) for n in (fields if fields is not None else getattr(spec, "fields", {}))]
    units = getattr(spec, "units", {}) or {}
    p = np.asarray(predicted, dtype=np.float64)
    r = np.asarray(reference, dtype=np.float64)
    if p.shape != r.shape:
        return {"verdict": NOT_ASSESSED, "model": model, "tolerance": float(tolerance), "cases": list(cases),
                "fields": names, "gates": [],
                "reason": f"the prediction has shape {p.shape}, the reference {r.shape} — a gate does not compare two "
                          "different point sets"}
    if p.ndim == 1:
        p, r = p[:, None], r[:, None]
    if p.shape[1] != len(names):
        return {"verdict": NOT_ASSESSED, "model": model, "tolerance": float(tolerance), "cases": list(cases),
                "fields": names, "gates": [],
                "reason": f"the prediction carries {p.shape[1]} channel(s) but {len(names)} field(s) were named"}
    asked = gate_ids(gates)
    rows: list[dict[str, Any]] = []
    failed = not_asked = False
    for k, name in enumerate(names):
        unit = units.get(name, "1")
        column = p[:, k]
        field = Field.from_array(name, column, unit=unit)
        bundle = PhysicsDataBundle.from_arrays({field.data.key: column}, fields=[field], source="trained model")
        report = run_surrogate_gates(bundle, reference=r[:, k], field=name, model=str(model),
                                     tolerance=float(tolerance), gates=asked)
        for gate in report.results:
            failed |= gate.passed is False
            not_asked |= gate.passed is None
            rows.append({"field": name, "unit": unit, "gate": gate.check_id, "passed": gate.passed,
                         "value": gate.value, "tolerance": gate.tolerance, "detail": gate.detail})
    return {"verdict": FAILED if failed else NOT_ASSESSED if not_asked else APPROVED, "model": str(model),
            "tolerance": float(tolerance), "cases": list(cases), "fields": names, "gates": rows, "reason": ""}


def verify_saved_run(spec: Any, dataset: Any, result: dict[str, Any], *, tolerance: float = 0.05,
                     gates: Sequence[str] | str = ("accuracy",), model: str | None = None) -> dict[str, Any]:
    """The gates on the prediction a run filed, for the row named ``model`` (default: the first scored row).

    ``result`` is what ``pinneapple_arena.fieldbench.run_experiment`` returns; the prediction is read from
    ``result["paths"]["predictions"]`` and the reference from ``dataset`` (which must be the dataset the run used, node
    for node — the caller subsamples the same way, and a mismatch is reported instead of compared)."""
    best = next((row for row in result.get("rows", []) if row.get("rel_l2_mean") is not None), None)
    if best is None:
        return {"verdict": NOT_ASSESSED, "model": model or "", "tolerance": float(tolerance), "cases": [],
                "fields": list(getattr(spec, "fields", {})), "gates": [],
                "reason": "no architecture finished training"}
    name = str(model or best["architecture"])
    stored = (result.get("paths") or {}).get("predictions")
    if not stored:
        return {"verdict": NOT_ASSESSED, "model": name, "tolerance": float(tolerance), "cases": [], "fields": [],
                "gates": [], "reason": "the experiment saved no predictions"}
    cases = [str(c) for c in dataset.splits["test"]]
    names = [str(n) for n in spec.fields]
    with np.load(stored) as saved:
        missing = [i for i in range(len(cases)) if f"{name}__{i}" not in saved]
        if missing:
            return {"verdict": NOT_ASSESSED, "model": name, "tolerance": float(tolerance), "cases": cases,
                    "fields": names, "gates": [], "reason": f"predictions missing for test cases {missing}"}
        predicted = np.concatenate([np.asarray(saved[f"{name}__{i}"]).reshape(-1, len(names))
                                    for i in range(len(cases))])
    reference = np.concatenate([np.asarray(dataset[c].target()).reshape(-1, len(names)) for c in cases])
    return verify_predictions(spec, predicted, reference, fields=names, tolerance=tolerance, gates=gates,
                              model=name, cases=cases)
