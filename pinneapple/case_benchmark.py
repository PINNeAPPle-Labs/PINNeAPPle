"""Compare case adapters without selecting models on held-out test metrics."""

import math
import time
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BenchmarkResult:
    trials: tuple

    def leaderboard(self):
        rows = []
        for name in sorted({r["architecture"] for r in self.trials}):
            trials = [r for r in self.trials if r["architecture"] == name]
            valid = [r for r in trials if r["status"] == "ok"]
            scores = [r["validation_rmse"] for r in valid]
            rows.append(
                {
                    "architecture": name,
                    "completed": len(valid),
                    "attempted": len(trials),
                    "validation_rmse_mean": float(np.mean(scores)) if scores else None,
                    "validation_rmse_std": float(np.std(scores)) if scores else None,
                }
            )
        return sorted(
            rows,
            key=lambda r: (
                r["completed"] != r["attempted"],
                r["validation_rmse_mean"] if r["validation_rmse_mean"] is not None else math.inf,
            ),
        )

    def best(self, *, verified_only=True):
        """Rank by validation only; require every seed to pass when verified_only."""
        for row in self.leaderboard():
            trials = [t for t in self.trials if t["architecture"] == row["architecture"]]
            if not trials or any(t["status"] != "ok" for t in trials):
                continue
            if verified_only and any(t.get("verification_status") != "APPROVED" for t in trials):
                continue
            return row
        raise ValueError("No eligible benchmark candidate")


def benchmark_prepared(
    datasets,
    *,
    adapter_factories,
    seeds=(0, 1, 2),
    budget_seconds=60.0,
    verification_cases=None,
    required_gates=("accuracy", "boundary", "residual"),
    verification_options=None,
):
    if not datasets or set(datasets) != set(adapter_factories):
        raise ValueError("Provide one dataset and adapter factory per architecture")
    seeds = tuple(seeds)
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or not math.isfinite(budget_seconds)
        or budget_seconds <= 0
    ):
        raise ValueError("Invalid seeds or budget")
    reference = None
    for dataset in datasets.values():
        signature = []
        groups = []
        for name in ("train", "validation", "test"):
            records = dataset.partitions[name]
            if not records:
                raise ValueError("Empty partition")
            ids = [(r["case_id"], r["geometry_id"]) for r in records]
            if len(set(ids)) != len(ids):
                raise ValueError("Duplicate case")
            signature.append(frozenset(ids))
            groups.append({g for _, g in ids})
        if any(groups[i] & groups[j] for i in range(3) for j in range(i + 1, 3)):
            raise ValueError("Geometry leakage")
        if reference is not None and signature != reference:
            raise ValueError("All architectures must use identical case partitions")
        reference = signature
    trials = []
    for name, dataset in datasets.items():
        for seed in seeds:
            row = {"architecture": name, "seed": seed, "verification_status": "NOT_EVALUATED"}
            start = time.monotonic()
            try:
                adapter = adapter_factories[name](dataset)
                model = adapter.fit(
                    train=dataset.partitions["train"],
                    validation=dataset.partitions["validation"],
                    seed=seed,
                    budget_seconds=budget_seconds,
                )
                val = adapter.evaluate(
                    model, test=dataset.partitions["validation"], normalizer=dataset.normalizer
                )
                score = float(val["rmse"])
                if not math.isfinite(score) or score < 0:
                    raise ValueError("Invalid validation RMSE")
                test = adapter.evaluate(
                    model, test=dataset.partitions["test"], normalizer=dataset.normalizer
                )
                row.update(status="ok", validation_rmse=score, test_metrics=test)
                if verification_cases is not None:
                    from .case_verification import verify_cases

                    try:
                        cases = tuple(
                            verification_cases(
                                name, adapter, model, dataset.partitions["test"], dataset.normalizer
                            )
                        )
                        expected = {r["case_id"] for r in dataset.partitions["test"]}
                        if {c["case_id"] for c in cases} != expected:
                            raise ValueError("Verification must cover exactly the held-out cases")
                        report = verify_cases(
                            cases, required=required_gates, options=verification_options
                        )
                        row.update(
                            verification_status=report.status, verification_reports=report.reports
                        )
                    except Exception as exc:
                        row["verification_error"] = f"{type(exc).__name__}: {exc}"
            except Exception as exc:
                row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            row["elapsed_seconds"] = time.monotonic() - start
            trials.append(row)
    return BenchmarkResult(tuple(trials))
