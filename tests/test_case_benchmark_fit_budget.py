"""Development-fit budget admission using only fake adapters and an isolated clock."""

from types import SimpleNamespace

import pytest

from pinneapple import case_benchmark as benchmark


def dataset():
    return SimpleNamespace(
        normalizer=None,
        partitions={
            name: [{"case_id": name, "geometry_id": name}]
            for name in ("train", "validation", "test")
        },
    )


@pytest.fixture
def run(monkeypatch):
    clock = [0.0]
    calls = []
    monkeypatch.setattr(benchmark, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    class Adapter:
        def __init__(self, name, score, durations):
            self.name = name
            self.score = score
            self.durations = durations

        def fit(self, *, train, validation, seed, budget_seconds):
            calls.append((self.name, seed, "fit"))
            assert budget_seconds == 2.0
            clock[0] += self.durations[seed]
            return seed

        def evaluate(self, model, *, test, normalizer):
            partition = test[0]["case_id"]
            calls.append((self.name, model, partition))
            clock[0] += 5.0
            return {"rmse": self.score}

    def fit_candidates(candidates, *, seeds=(0,)):
        def factory(name, score, durations):
            def create(_):
                clock[0] += 7.0
                return Adapter(name, score, durations)

            return create

        result = benchmark.benchmark_prepared(
            {name: dataset() for name in candidates},
            adapter_factories={
                name: factory(name, score, durations)
                for name, (score, durations) in candidates.items()
            },
            seeds=seeds,
            budget_seconds=2.0,
        )
        return result, calls

    return fit_candidates


def test_over_budget_best_score_cannot_reach_validation_or_locked_test(run):
    result, calls = run({"over": (0.1, [5.0]), "exact": (0.2, [2.0])})
    assert result.selected_architecture == "exact"
    assert calls == [
        ("over", 0, "fit"),
        ("exact", 0, "fit"),
        ("exact", 0, "validation"),
        ("exact", 0, "test"),
    ]
    over, exact = result.trials
    assert over["status"] == "failed"
    assert "budget" in over["error"].lower()
    assert over["fit_elapsed_seconds"] == 5.0
    assert over["test_status"] == "NOT_SELECTED"
    assert "validation_rmse" not in over
    assert "test_metrics" not in over
    assert exact["fit_elapsed_seconds"] == 2.0
    assert exact["elapsed_seconds"] == 14.0
    assert exact["locked_elapsed_seconds"] == 5.0
    assert exact["test_status"] == "ok"
    assert result.leaderboard()[0]["architecture"] == "exact"


def test_all_over_budget_abstains_without_touching_validation_or_locked_test(run):
    result, calls = run({"a": (0.1, [3.0]), "b": (0.2, [4.0])})
    assert result.selected_architecture is None
    assert calls == [("a", 0, "fit"), ("b", 0, "fit")]
    assert all(row["status"] == "failed" for row in result.trials)
    assert all(row["test_status"] == "NOT_SELECTED" for row in result.trials)
    with pytest.raises(ValueError, match="No eligible"):
        result.best(verified_only=False)


def test_one_over_budget_seed_excludes_whole_candidate(run):
    result, calls = run(
        {"partial": (0.1, [1.0, 3.0]), "eligible": (0.2, [1.0, 2.0])},
        seeds=(0, 1),
    )
    assert result.selected_architecture == "eligible"
    assert ("partial", 1, "validation") not in calls
    assert not any(name == "partial" and split == "test" for name, _, split in calls)
    assert [(name, seed) for name, seed, split in calls if split == "test"] == [
        ("eligible", 0),
        ("eligible", 1),
    ]
    partial, eligible = sorted(
        result.leaderboard(), key=lambda row: row["architecture"], reverse=True
    )
    assert partial["architecture"] == "partial"
    assert partial["completed"] == 1
    assert eligible["completed"] == 2
