"""Per-term loss tracking: what each term is worth, how it is weighted, and what it pushes on.

A combined loss is one number, and one number is exactly what a reader cannot diagnose. When training
stalls the question is always *which term* — the data fit, the residual, a boundary condition — and by
how much its weight has drifted. The balancers in ``pinneapple_neural.trainer`` answer the second half
(GradNorm, SoftAdapt, ReLoBRaLo, NTK); nothing answered the first, so a run's history was a total and
the terms behind it were gone.

:class:`LossTracker` records, per step, for each named term: its value, the weight in force, and the
norm of the gradient it contributed to the parameters. That last column is the one a balancer is
really reacting to, and it is measured, not inferred — a term whose gradient norm collapses to zero is
no longer training anything, whatever its weight says.

The tracker holds no policy. It does not decide weights, average anything away or stop a run; it
records what was passed to it and reports totals that reconcile with the combined loss. Where a
weighting scheme is wanted, it comes from ``pinneapple_neural.trainer``'s balancers, which is a
different job.

    from pinneapple_core.loss_tracking import LossTracker

    tracker = LossTracker(parameters=model.parameters())
    tracker.record({"pde": loss_pde, "bc": loss_bc}, weights={"pde": 1.0, "bc": 10.0})
    tracker.summary()["terms"]["bc"]["gradient_norm"]   # what the term actually pushes with
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

#: A gradient norm below this fraction of the largest one is reported as "not training anything",
#: which is a statement about the recorded step and not a threshold with a physical meaning.
NEGLIGIBLE_FRACTION = 1e-9


@dataclass(frozen=True)
class TermRecord:
    """One term at one step."""

    step: int
    name: str
    value: float
    weight: float
    weighted: float
    gradient_norm: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "name": self.name,
            "value": self.value,
            "weight": self.weight,
            "weighted": self.weighted,
            "gradient_norm": self.gradient_norm,
        }


@dataclass
class LossTracker:
    """Records the terms of a combined loss, step by step, with their weight and gradient norm."""

    parameters: Any = None
    records: list[TermRecord] = field(default_factory=list)
    _step: int = 0

    def record(self, terms: dict[str, Any], weights: dict[str, float] | None = None) -> dict[str, TermRecord]:
        """Snapshot one step. Returns the records keyed by name, so a caller can assert on them."""
        weights = weights or {}
        captured: dict[str, TermRecord] = {}
        for name, tensor in terms.items():
            value = _to_float(tensor)
            weight = float(weights.get(name, 1.0))
            gradient_norm = _gradient_norm(tensor, self.parameters)
            record = TermRecord(
                step=self._step,
                name=name,
                value=value,
                weight=weight,
                weighted=value * weight,
                gradient_norm=gradient_norm,
            )
            self.records.append(record)
            captured[name] = record
        self._step += 1
        return captured

    def history(self) -> list[dict[str, Any]]:
        return [record.to_dict() for record in self.records]

    def summary(self) -> dict[str, Any]:
        """Per term: last value, last weight, first-to-last drift, gradient norm, and the total."""
        names = sorted({record.name for record in self.records})
        by_name: dict[str, list[TermRecord]] = {name: [] for name in names}
        for record in self.records:
            by_name[record.name].append(record)

        terms: dict[str, dict[str, Any]] = {}
        for name, series in by_name.items():
            first, last = series[0], series[-1]
            terms[name] = {
                "value": last.value,
                "weight": last.weight,
                "weighted": last.weighted,
                "weight_drift": last.weight - first.weight,
                "gradient_norm": last.gradient_norm,
                "steps": len(series),
            }

        norms = [t["gradient_norm"] for t in terms.values() if t["gradient_norm"] is not None]
        largest = max(norms) if norms else None
        if largest:
            for info in terms.values():
                norm = info["gradient_norm"]
                info["negligible"] = bool(norm is not None and norm < NEGLIGIBLE_FRACTION * largest)
        return {
            "steps": self._step,
            "terms": terms,
            "total": sum(info["weighted"] for info in terms.values()),
        }

    def dominant(self) -> str | None:
        """The term with the largest weighted contribution at the last step, or ``None`` if empty."""
        summary = self.summary()
        if not summary["terms"]:
            return None
        return max(summary["terms"], key=lambda name: summary["terms"][name]["weighted"])


def _to_float(tensor: Any) -> float:
    """A scalar out of whatever the term returned: a ``float``, a numpy scalar or a torch tensor."""
    if hasattr(tensor, "detach"):
        return float(tensor.detach().cpu().item())
    if hasattr(tensor, "item"):
        return float(tensor.item())
    return float(tensor)


def _gradient_norm(tensor: Any, parameters: Any) -> float | None:
    """||d term / d parameters|| for the parameters that are differentiable, or ``None``.

    ``None`` is the honest answer for a term that is a plain number or comes from a model whose
    parameters were not given: a zero would read as "this term trains nothing", which is a different
    and much stronger statement.
    """
    if parameters is None or not hasattr(tensor, "backward"):
        return None
    differentiable = [p for p in parameters if getattr(p, "requires_grad", False)]
    if not differentiable:
        return None
    try:
        import torch

        grads = torch.autograd.grad(tensor, differentiable, retain_graph=True, allow_unused=True)
    except Exception:
        return None
    squares = [float((g.detach() ** 2).sum()) for g in grads if g is not None]
    if not squares:
        return None
    return float(sum(squares) ** 0.5)
