"""Compare case adapters without selecting models on held-out test metrics."""

import math
import time
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BenchmarkResult:
    trials: tuple
    selected_architecture: str | None = None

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
        """Return the preselected development winner, never choose a runner-up using locked test.

        When the selected candidate fails or lacks final independent verification,
        verified_only refuses rather than adaptively reusing the locked holdout.
        """
        if self.selected_architecture is None:
            raise ValueError("No eligible benchmark candidate")
        row = next(r for r in self.leaderboard() if r["architecture"] == self.selected_architecture)
        trials = [t for t in self.trials if t["architecture"] == self.selected_architecture]
        if verified_only and any(t.get("test_status") != "ok" or
                                 t.get("verification_status") != "APPROVED" for t in trials):
            raise ValueError("Preselected development winner failed or lacks locked verification; do not select a runner-up on this holdout")
        return row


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
        all_cases = set()
        for name in ("train", "validation", "test"):
            records = dataset.partitions[name]
            if not records:
                raise ValueError("Empty partition")
            ids = [(r["case_id"], r["geometry_id"]) for r in records]
            case_ids = [case for case,_ in ids]
            if (len(set(case_ids)) != len(ids) or all_cases & set(case_ids)
                    or any(not case or not group for case,group in ids)):
                raise ValueError("Duplicate or missing case/geometry identity")
            all_cases.update(case_ids)
            signature.append(frozenset(ids))
            groups.append({g for _, g in ids})
        if any(groups[i] & groups[j] for i in range(3) for j in range(i + 1, 3)):
            raise ValueError("Geometry leakage")
        if reference is not None and signature != reference:
            raise ValueError("All architectures must use identical case partitions")
        reference = signature
    trials = []
    winner = None
    winner_score = None
    winner_models = []
    # Hold at most the current architecture and the provisional winner in memory.
    # Train/evaluate development only; the locked labels are not scored during candidate selection.
    for name, dataset in datasets.items():
        current = []
        for seed in seeds:
            row = {"architecture": name, "seed": seed, "verification_status": "NOT_EVALUATED",
                   "test_status": "NOT_SELECTED"}
            start = time.monotonic()
            try:
                adapter = adapter_factories[name](dataset)
                fit_started = time.monotonic()
                try:
                    model = adapter.fit(
                        train=dataset.partitions["train"],
                        validation=dataset.partitions["validation"],
                        seed=seed,
                        budget_seconds=budget_seconds,
                    )
                finally:
                    row["fit_elapsed_seconds"] = time.monotonic() - fit_started
                # The adapter's budget is cooperative. Refuse an overrun after fit
                # returns, without scoring validation or accessing the locked test.
                if row["fit_elapsed_seconds"] > budget_seconds:
                    raise ValueError(
                        f"Fit exceeded budget: {row['fit_elapsed_seconds']:.6g}s > {budget_seconds:.6g}s"
                    )
                val = adapter.evaluate(model, test=dataset.partitions["validation"],
                                       normalizer=dataset.normalizer)
                score = float(val["rmse"])
                if not math.isfinite(score) or score < 0:
                    raise ValueError("Invalid validation RMSE")
                row.update(status="ok", validation_rmse=score)
                current.append((adapter, model, row))
            except Exception as exc:
                row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            row["elapsed_seconds"] = time.monotonic() - start
            trials.append(row)
        if len(current) == len(seeds):
            rank = (float(np.mean([row["validation_rmse"] for _,_,row in current])), name)
            if winner_score is None or rank < winner_score:
                winner, winner_score, winner_models = name, rank, current
    # Freeze selection before any locked scoring. A failed winner is not a license
    # to try the runner-up on the same final holdout.
    if winner is not None:
        dataset = datasets[winner]
        for adapter, model, row in winner_models:
            start = time.monotonic()
            try:
                test = adapter.evaluate(model, test=dataset.partitions["test"],
                                        normalizer=dataset.normalizer)
                if not isinstance(test, dict) or not math.isfinite(float(test["rmse"])) or float(test["rmse"]) < 0:
                    raise ValueError("Invalid locked test RMSE")
                row.update(test_status="ok", test_metrics=test)
            except Exception as exc:
                row.update(test_status="failed", test_error=f"{type(exc).__name__}: {exc}")
            if row["test_status"] == "ok" and verification_cases is not None:
                from .case_verification import verify_cases
                try:
                    cases = tuple(verification_cases(winner, adapter, model,
                                                     dataset.partitions["test"], dataset.normalizer))
                    expected = {r["case_id"] for r in dataset.partitions["test"]}
                    if {c["case_id"] for c in cases} != expected:
                        raise ValueError("Verification must cover exactly the held-out cases")
                    report = verify_cases(cases, required=required_gates, options=verification_options)
                    row.update(verification_status=report.status, verification_reports=report.reports)
                except Exception as exc:
                    row["verification_error"] = f"{type(exc).__name__}: {exc}"
            row["locked_elapsed_seconds"] = time.monotonic() - start
    return BenchmarkResult(tuple(trials), selected_architecture=winner)
