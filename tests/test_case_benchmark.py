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


def test_only_development_winner_touches_locked_and_cannot_fallback(monkeypatch):
    calls=[]
    class Spy(Adapter):
        def __init__(self,name,score):
            super().__init__(score)
            self.name=name
        def evaluate(self,model,*,test,normalizer):
            calls.append((self.name,test[0]["case_id"]))
            return super().evaluate(model,test=test,normalizer=normalizer)
    result = benchmark_prepared({"a":dataset(),"b":dataset()},
        adapter_factories={"a":lambda d:Spy("a",1),"b":lambda d:Spy("b",2)}, seeds=[0,1],
        verification_cases=lambda name,*args:[])
    assert calls == [("a","validation"),("a","validation"),("b","validation"),("b","validation"),
                     ("a","test"),("a","test")]
    assert result.selected_architecture=="a"
    assert result.best(verified_only=False)["architecture"]=="a"
    assert all("test_metrics" not in r for r in result.trials if r["architecture"]=="b")
    with pytest.raises(ValueError,match="Preselected"):
        result.best()


def test_failed_locked_score_does_not_change_development_ranking():
    class BadLocked(Adapter):
        def evaluate(self, model, *, test, normalizer):
            if test[0]["case_id"]=="test":
                return {"rmse":float("nan")}
            return super().evaluate(model,test=test,normalizer=normalizer)
    result=benchmark_prepared({"a":dataset(),"b":dataset()},
        adapter_factories={"a":lambda d:BadLocked(1),"b":lambda d:Adapter(2)}, seeds=[0])
    assert result.selected_architecture=="a"
    assert result.leaderboard()[0]["architecture"]=="a"
    assert result.trials[0]["test_status"]=="failed"
    assert result.trials[1]["test_status"]=="NOT_SELECTED"


def test_duplicate_case_id_cannot_cross_groups():
    a=dataset()
    a.partitions["test"][0]["case_id"]="train"
    with pytest.raises(ValueError,match="Duplicate"):
        benchmark_prepared({"a":a},adapter_factories={"a":lambda d:Adapter(1)},seeds=[0])


def test_public_case_benchmark_freezes_selection_before_locked(monkeypatch):
    import pinneapple as pp
    from pinneapple.case_dataset import CaseDataset
    from pinneapple.case_workflow import CaseWorkflow
    calls=[]
    class Spy(Adapter):
        def __init__(self,name,score):
            super().__init__(score)
            self.name=name
        def evaluate(self, model, *, test, normalizer):
            calls.append((self.name,test[0]["case_id"]))
            return super().evaluate(model,test=test,normalizer=normalizer)
    monkeypatch.setattr(CaseWorkflow,"prepare",lambda self,data,name:dataset())
    monkeypatch.setattr(CaseWorkflow,"adapter",lambda self,name,prepared:Spy(name,1 if name=="a" else 2))
    result=pp.surrogate.benchmark(CaseDataset((),{}),architectures=["a","b"],
                                  workflow={"targets":("temperature",)},seeds=[0])
    assert result.selected_architecture=="a"
    assert calls==[("a","validation"),("b","validation"),("a","test")]
