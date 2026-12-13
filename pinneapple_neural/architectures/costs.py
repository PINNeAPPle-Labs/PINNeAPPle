"""What each architecture costs: parameters, memory and time, measured on the instance the probe builds.

The registry records what a model *takes*; it records nothing about what it *costs*, and cost is the second
question anyone asks. A transformer with 40 million parameters and a 2-D FNO with 200 thousand are both
"grid" models, and choosing between them without the number is a guess. ``pinneapple_catalog.costs`` has
measured costs for *methods*; this is per architecture.

The measurement is deliberately the same instance :func:`pinneapple_neural.surrogate_interface.probe` builds —
same representation, same constructor kwargs, same batch — because two tables that drifted apart would measure
one model and report another. What is recorded:

``parameters``
    the count from ``sum(p.numel())``, not an estimate from the layer sizes.
``bytes_training``
    weights plus gradients plus two Adam moments, at four bytes each: the four copies a training step holds.
``bytes_inference``
    weights alone.
``seconds_build``
    the constructor, measured.
``seconds_forward``
    one forward pass on the probe batch, measured, after a warm-up.

An architecture that cannot be built here is reported with the reason and **no numbers**. A cost table with a
guessed parameter count is worse than one with a hole in it: the hole is visible and the guess is not.

    >>> from pinneapple_neural.architectures.costs import measure, table
    >>> measure("fno2d")["parameters"] > 0
    True
    >>> len(table()) >= 100
    True
"""
from __future__ import annotations

import time
from typing import Any

#: Bytes per floating-point number in the default dtype.
BYTES = 4

#: The copies of the weights a training step holds: the weights, their gradients, and two Adam moments.
TRAINING_COPIES = 4


def measure(name: str, *, repeats: int = 3) -> dict[str, Any]:
    """Build ``name`` the way the probe does and measure it. Reports the reason instead of numbers on failure."""

    from pinneapple_neural.surrogate_interface import Surrogate, synthetic

    settings = synthetic(name)
    if settings is None:
        return {"name": name, "measured": False, "reason": "no synthetic instance is defined for this input kind"}
    representation, kwargs, batch = settings

    started = time.perf_counter()
    try:
        surrogate = Surrogate.build(name, representation=representation, **kwargs)
    except Exception as exc:  # noqa: BLE001 - the reason is the answer, not a crash
        return {"name": name, "measured": False, "reason": f"{type(exc).__name__}: {exc}"}
    seconds_build = time.perf_counter() - started

    # the forward pass comes first: a LazyModule has UninitializedParameter until it runs, and counting before
    # that raises rather than reporting zero
    seconds_forward = _forward_seconds(surrogate.model, batch, repeats)
    parameters = _parameters(surrogate.model)
    return {
        "name": name,
        "measured": True,
        "reason": "",
        "parameters": parameters,
        "bytes_inference": parameters * BYTES,
        "bytes_training": parameters * BYTES * TRAINING_COPIES,
        "seconds_build": seconds_build,
        "seconds_forward": seconds_forward,
        "input_kind": _input_kind(name),
    }


def _parameters(model: Any) -> int:
    """The parameter count, skipping any that a lazy module has not materialised."""
    import torch

    total = 0
    for parameter in model.parameters():
        if isinstance(parameter, torch.nn.parameter.UninitializedParameter):
            continue
        total += int(parameter.numel())
    return total


def _forward_seconds(model: Any, batch: dict[str, Any], repeats: int) -> float | None:
    """One forward pass, after a warm-up, or ``None`` when the model does not answer this batch."""
    import torch

    def once() -> None:
        with torch.no_grad():
            if hasattr(model, "forward_batch"):
                model.forward_batch(batch)
            else:
                model(batch.get("x", batch))

    try:
        once()  # warm-up: the first call pays for lazy initialisation and is not the cost
    except Exception:  # noqa: BLE001
        return None
    started = time.perf_counter()
    for _ in range(max(1, repeats)):
        once()
    return (time.perf_counter() - started) / max(1, repeats)


def _input_kind(name: str) -> str:
    from pinneapple_neural.architectures.capabilities import capabilities

    cap = capabilities().get(name)
    return cap.input_kind if cap is not None else ""


def table() -> list[dict[str, Any]]:
    """Every registered architecture with its measured cost, sorted by parameter count.

    Unmeasured architectures sort last, so a reader sees the numbers first and the gaps explicitly.
    """
    from pinneapple_neural.architectures.capabilities import capabilities

    rows = [measure(name) for name in sorted(capabilities())]
    rows.sort(key=lambda row: (not row["measured"], row.get("parameters", 0), row["name"]))
    return rows


def summary() -> dict[str, Any]:
    """How many were measured, and the span of the ones that were."""
    rows = table()
    measured = [row for row in rows if row["measured"]]
    return {
        "registered": len(rows),
        "measured": len(measured),
        "unmeasured": len(rows) - len(measured),
        "parameters_min": min((row["parameters"] for row in measured), default=0),
        "parameters_max": max((row["parameters"] for row in measured), default=0),
        "largest": max(measured, key=lambda row: row["parameters"])["name"] if measured else "",
        "smallest": min(measured, key=lambda row: row["parameters"])["name"] if measured else "",
    }
