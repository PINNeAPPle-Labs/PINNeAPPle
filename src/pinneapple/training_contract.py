"""Training adapter boundary for prepared case datasets.

No architecture is registered implicitly: a backend must implement the
contract and consume the supplied partitions without re-splitting.
"""

import math
from dataclasses import dataclass
from typing import Any, Protocol


class TrainingAdapter(Protocol):
    def fit(self, *, train, validation, seed: int, budget_seconds: float) -> Any: ...
    def evaluate(self, model, *, test, normalizer) -> dict: ...


@dataclass(frozen=True)
class TrainingResult:
    architecture: str
    model: Any
    metrics: dict
    seed: int
    verification_status: str = "NOT_EVALUATED"


def fit_prepared(dataset, *, adapter: TrainingAdapter, seed=0, budget_seconds=60.0):
    if not math.isfinite(budget_seconds) or budget_seconds <= 0:
        raise ValueError("Training budget must be finite and positive")
    from .case_qualification import enforce_admission

    enforce_admission(dataset)
    parts = dataset.partitions
    names = ("train", "validation", "test")
    if any(not parts.get(name) for name in names):
        raise ValueError("All three partitions must be nonempty")
    groups = [{row["geometry_id"] for row in parts[name]} for name in names]
    if any(groups[i] & groups[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("Geometry leakage across partitions")
    model = adapter.fit(
        train=parts["train"],
        validation=parts["validation"],
        seed=seed,
        budget_seconds=budget_seconds,
    )
    metrics = adapter.evaluate(model, test=parts["test"], normalizer=dataset.normalizer)
    if not isinstance(metrics, dict):
        raise TypeError("Adapter evaluation must return a metric dictionary")
    return TrainingResult(dataset.architecture, model, metrics, seed)
