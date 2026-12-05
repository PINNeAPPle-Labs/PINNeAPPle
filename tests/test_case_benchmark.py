from types import SimpleNamespace
import pytest
from pinneapple.case_benchmark import benchmark_prepared


def dataset():
    return SimpleNamespace(normalizer=None, partitions={
        name: [{"case_id": name, "geometry_id": name}]
        for name in ("train", "validation", "test")})


class Adapter:
    def __init__(self, score):
        self.score = score

    def fit(self, *, train, validation, seed, budget_seconds):
        assert train[0]["case_id"] == "train"
        assert validation[0]["case_id"] == "validation"
        return seed

    def evaluate(self, model, *, test, normalizer):
        return {"rmse": self.score if test[0]["case_id"] == "validation" else 10-self.score}


def test_rank_by_validation():
    result = benchmark_prepared({"a": dataset(), "b": dataset()},
        adapter_factories={"a": lambda d: Adapter(1), "b": lambda d: Adapter(2)})
    assert len(result.trials) == 6
    assert result.leaderboard()[0]["architecture"] == "a"
    assert all(r["verification_status"] == "NOT_EVALUATED" for r in result.trials)


def test_mismatched_cases():
    a, b = dataset(), dataset()
    b.partitions["test"][0]["case_id"] = "different"
    with pytest.raises(ValueError, match="identical"):
        benchmark_prepared({"a": a, "b": b}, adapter_factories={"a": None, "b": None})


def test_failed_trial():
    result = benchmark_prepared({"a": dataset()}, adapter_factories={"a": lambda d: None}, seeds=[0])
    assert result.trials[0]["status"] == "failed"
    assert result.leaderboard()[0]["completed"] == 0


def test_verification_incomplete_coverage():
    result = benchmark_prepared({"a": dataset()},
        adapter_factories={"a": lambda d: Adapter(1)}, seeds=[0],
        verification_cases=lambda *args: [])
    row = result.trials[0]
    assert row["status"] == "ok"
    assert row["verification_status"] == "NOT_EVALUATED"
    assert "held-out" in row["verification_error"]


def test_verification_callback_failure():
    def fail(*args):
        raise RuntimeError("missing prediction")
    result = benchmark_prepared({"a": dataset()},
        adapter_factories={"a": lambda d: Adapter(1)}, seeds=[0],
        verification_cases=fail)
    assert result.trials[0]["verification_status"] == "NOT_EVALUATED"
    assert "missing prediction" in result.trials[0]["verification_error"]
